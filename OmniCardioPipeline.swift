
import Foundation
import CoreML

/// OmniCardio PPG -> ECG inference using Xcode-generated Core ML model classes.
///
/// Required Core ML models:
/// - PPGEncoderLatent.mlpackage
/// - CardioLM_Transformer.mlpackage
/// - ECGDecoder.mlpackage

public final class OmniCardioPipeline {

    private let encoder: PPGEncoderLatent
    private let transformer: CardioLM_Transformer
    private let decoder: ECGDecoder

    private let conditionLength = 106
    private let maxSequenceLength = 208
    private let predictionLength = 100
    private let hiddenSize = 512

    private let targetModality: Int32 = 2
    private let targetOffset: Float = 100.0

    public init(
        configuration: MLModelConfiguration = MLModelConfiguration()
    ) throws {

        try CardioLMWeights.validate()

        encoder = try PPGEncoderLatent(
            configuration: configuration
        )

        transformer = try CardioLM_Transformer(
            configuration: configuration
        )

        decoder = try ECGDecoder(
            configuration: configuration
        )
    }

    // MARK: - Complete Pipeline

    public func predict(
        ppg: [Float],
        taskID: Int32 = 2
    ) throws -> CardioPipelineResult {

        guard ppg.count == 500 else {
            throw CardioPipelineError.invalidInput(
                "Expected exactly 500 PPG samples; got \(ppg.count)."
            )
        }

        // This pipeline specifically performs PPG -> ECG translation.
        guard taskID == 2 else {
            throw CardioPipelineError.invalidInput(
                "PPG to ECG translation requires Task.TRANSLATE (taskID: 2)."
            )
        }

        // 1. PPG Encoder
        let latent = try runEncoder(ppg)

        // 2. Q0 Quantization
        let ppgCodes = quantizeQ0(latent)

        guard ppgCodes.count == 100 else {
            throw CardioPipelineError.invalidModelOutput(
                "PPG encoder/quantizer code count"
            )
        }

        // 3. CardioLM Autoregressive Generation
        let generated = try autoregress(
            ppgCodes: ppgCodes,
            taskID: taskID
        )

        // 4. ECG Decoder
        let ecg = try runDecoder(codes: generated)

        return CardioPipelineResult(
            ecg: ecg,
            generatedCodes: generated
        )
    }

    // MARK: - Encoder

    private func runEncoder(
        _ ppg: [Float]
    ) throws -> [Float] {

        let input = try makeArray([1, 1, 500])

        for i in 0..<500 {
            setFloat(input, i, ppg[i])
        }

        let provider = try MLDictionaryFeatureProvider(
            dictionary: [
                "waveform": input
            ]
        )

        let output = try encoder.model.prediction(
            from: provider
        )

        guard let latent = output
            .featureValue(for: "latent")?
            .multiArrayValue,
              latent.shape.map(\.intValue) == [1, 8, 100]
        else {
            throw CardioPipelineError.invalidModelOutput(
                "PPGEncoderLatent.latent [1,8,100]"
            )
        }

        // Convert channel-first [1,8,100]
        // into time-major [100,8].

        var timeMajor = [Float](
            repeating: 0,
            count: 100 * 8
        )

        for t in 0..<100 {
            for c in 0..<8 {
                timeMajor[t * 8 + c] = floatValue(
                    latent,
                    c * 100 + t
                )
            }
        }

        return timeMajor
    }

    // MARK: - Q0 Quantization

    private func quantizeQ0(
        _ latent: [Float]
    ) -> [Int32] {

        let book = CardioLMWeights.q0Codebook

        var result = [Int32](
            repeating: 0,
            count: 100
        )

        for t in 0..<100 {

            var bestIndex = 0
            var bestDistance = Float.greatestFiniteMagnitude

            for k in 0..<64 {

                var distance: Float = 0

                for c in 0..<8 {

                    let delta =
                        latent[t * 8 + c] -
                        book[k * 8 + c]

                    distance += delta * delta
                }

                if distance < bestDistance {
                    bestDistance = distance
                    bestIndex = k
                }
            }

            result[t] = Int32(bestIndex)
        }

        return result
    }

    // MARK: - CardioLM Autoregressive Generation

    private func autoregress(
        ppgCodes: [Int32],
        taskID: Int32
    ) throws -> [Int32] {

        guard ppgCodes.count == 100 else {
            throw CardioPipelineError.invalidInput(
                "Expected 100 PPG codes."
            )
        }

        guard taskID == 2 else {
            throw CardioPipelineError.invalidInput(
                "Autoregressive translation requires taskID 2."
            )
        }

        var generated = [Int32](
            repeating: 0,
            count: predictionLength
        )

        for step in 0..<predictionLength {

            let actualLength = conditionLength + 2 + step

            let tokens = try makeArray([
                1,
                NSNumber(value: maxSequenceLength),
                NSNumber(value: hiddenSize)
            ])

            let allowed = try makeArray([
                1,
                1,
                NSNumber(value: maxSequenceLength),
                NSNumber(value: maxSequenceLength)
            ])

            let positions = try makeArray([
                1,
                NSNumber(value: maxSequenceLength)
            ])

            let modalities = try makeArray(
                [
                    1,
                    NSNumber(value: maxSequenceLength)
                ],
                dataType: .int32
            )

            // MARK: Condition Prefix
            //
            // 0       : PPG open
            // 1...100 : PPG content
            // 101     : PPG close
            // 102     : BP open
            // 103     : BP close
            // 104     : ECG open
            // 105     : ECG close

            for i in 0..<conditionLength {

                let isContent = (1...100).contains(i)

                // Modality IDs:
                // PPG = 1
                // BP  = 2
                // ECG = 3

                let modalityID: Int32

                if i <= 101 {
                    modalityID = 1
                } else if i <= 103 {
                    modalityID = 2
                } else {
                    modalityID = 3
                }

                setInt(
                    modalities,
                    i,
                    modalityID
                )

                // Position IDs must follow Python
                // build_condition_layout().

                let position: Float

                switch i {

                case 0:
                    // PPG open
                    position = 0

                case 1...100:
                    // PPG content
                    position = Float(i)

                case 101:
                    // PPG close
                    position = 101

                case 102:
                    // BP open: empty modality
                    position = 0

                case 103:
                    // BP close
                    position = 101

                case 104:
                    // ECG open: empty target modality
                    position = 0

                case 105:
                    // ECG close
                    position = 101

                default:
                    position = 0
                }

                setFloat(
                    positions,
                    i,
                    position
                )

                if isContent {

                    let code = Int(ppgCodes[i - 1])

                    guard (0..<64).contains(code) else {
                        throw CardioPipelineError.invalidInput(
                            "PPG code out of range."
                        )
                    }

                    addEmbedding(
                        row: code,
                        weights: CardioLMWeights.codebookEmbedding,
                        to: tokens,
                        tokenIndex: i
                    )

                } else {

                    let specialID: Int

                    switch i {

                    case 0:
                        specialID = 0

                    case 101:
                        specialID = 1

                    case 102:
                        specialID = 2

                    case 103:
                        specialID = 3

                    case 104:
                        specialID = 4

                    default:
                        specialID = 5
                    }

                    addEmbedding(
                        row: specialID,
                        weights: CardioLMWeights.specialTokenEmbedding,
                        to: tokens,
                        tokenIndex: i
                    )
                }
            }

            // MARK: Task Token
            // Index 106

            addEmbedding(
                row: Int(taskID),
                weights: CardioLMWeights.taskEmbedding,
                to: tokens,
                tokenIndex: 106
            )

            setFloat(positions, 106, 0)
            setInt(modalities, 106, 0)

            // MARK: Target BOS
            // Index 107

            addEmbedding(
                row: Int(2 * targetModality),
                weights: CardioLMWeights.specialTokenEmbedding,
                to: tokens,
                tokenIndex: 107
            )

            setFloat(
                positions,
                107,
                targetOffset
            )

            setInt(
                modalities,
                107,
                targetModality + 1
            )

            // MARK: Previous Generated Codes

            if step > 0 {

                for historyIndex in 0..<step {

                    let tokenIndex = 108 + historyIndex

                    let code = Int(generated[historyIndex])

                    guard (0..<64).contains(code) else {
                        throw CardioPipelineError.invalidInput(
                            "Generated code out of range."
                        )
                    }

                    addEmbedding(
                        row: code,
                        weights: CardioLMWeights.codebookEmbedding,
                        to: tokens,
                        tokenIndex: tokenIndex
                    )

                    setFloat(
                        positions,
                        tokenIndex,
                        targetOffset + Float(historyIndex + 1)
                    )

                    setInt(
                        modalities,
                        tokenIndex,
                        targetModality + 1
                    )
                }
            }

            // MARK: Attention Mask
            //
            // Condition prefix: bidirectional.
            // Target region: causal.
            // Padding: disallowed.

            for q in 0..<actualLength {

                for k in 0..<actualLength {

                    let permitted =
                        (
                            q < conditionLength &&
                            k < conditionLength
                        )
                        || k <= q

                    if permitted {

                        let flat =
                            q * maxSequenceLength + k

                        setFloat(
                            allowed,
                            flat,
                            1
                        )
                    }
                }
            }

            // MARK: Core ML Transformer

            let provider = try MLDictionaryFeatureProvider(
                dictionary: [
                    "tokens": tokens,
                    "allowed": allowed,
                    "position_ids": positions,
                    "modality_ids": modalities
                ]
            )

            let prediction = try transformer.model.prediction(
                from: provider
            )

            guard let logits = prediction
                .featureValue(for: "logits")?
                .multiArrayValue,
                  logits.shape.map(\.intValue) == [1, 208, 64]
            else {
                throw CardioPipelineError.invalidModelOutput(
                    "CardioLM_Transformer.logits [1,208,64]"
                )
            }

            // Select logits from the final active token.

            let rowOffset = (actualLength - 1) * 64

            var best = 0
            var bestValue = -Float.greatestFiniteMagnitude

            for code in 0..<64 {

                let value = floatValue(
                    logits,
                    rowOffset + code
                )

                if value > bestValue {
                    bestValue = value
                    best = code
                }
            }

            generated[step] = Int32(best)
        }

        return generated
    }

    // MARK: - Embeddings

    private func addEmbedding(
        row: Int,
        weights: [Float],
        to array: MLMultiArray,
        tokenIndex: Int
    ) {

        let source = row * hiddenSize
        let destination = tokenIndex * hiddenSize

        for d in 0..<hiddenSize {

            setFloat(
                array,
                destination + d,
                weights[source + d]
            )
        }
    }

    // MARK: - ECG Decoder

    private func runDecoder(
        codes: [Int32]
    ) throws -> [Float] {

        guard codes.count == 100 else {
            throw CardioPipelineError.invalidInput(
                "Expected exactly 100 ECG codes."
            )
        }

        let input = try makeArray(
            [1, 100, 1],
            dataType: .int32
        )

        for i in 0..<100 {

            guard (0..<64).contains(Int(codes[i])) else {
                throw CardioPipelineError.invalidInput(
                    "ECG code out of range."
                )
            }

            setInt(
                input,
                i,
                codes[i]
            )
        }

        let output = try decoder.model.prediction(
            from: MLDictionaryFeatureProvider(
                dictionary: [
                    "codes": input
                ]
            )
        )

        guard let waveform = output
            .featureValue(for: "ecg")?
            .multiArrayValue,
              waveform.count == 500
        else {
            throw CardioPipelineError.invalidModelOutput(
                "ECGDecoder.ecg [1,500]"
            )
        }

        return (0..<500).map {
            floatValue(waveform, $0)
        }
    }
}

// MARK: - Synthetic PPG Fixture

public extension OmniCardioPipeline {

    /// Deterministic synthetic PPG fixture.
    /// This is not a physiological test signal.

    static func makeSyntheticPPG() -> [Float] {

        (0..<500).map { i in

            let t = Float(i) / 125.0

            return
                0.35 * sin(2 * Float.pi * 1.2 * t)
                + 0.08 * sin(2 * Float.pi * 2.4 * t)
                + 0.015 * sin(2 * Float.pi * 0.2 * t)
        }
    }
}
