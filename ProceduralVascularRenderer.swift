import Foundation
import MetalKit
import QuartzCore
import SwiftUI
import simd

// MARK: - Swift <-> Metal Uniform & Geometry Structs (Phase 6.2 电影级微距皮下透视)

struct VascularUniforms {
    var screenInfo: SIMD4<Float> = .zero
    var flowInfo: SIMD4<Float> = .zero
    var fingerInfo: SIMD4<Float> = .zero
    var styleInfo: SIMD4<Float> = .zero
    var cameraInfo: SIMD4<Float> = .zero
}

struct RBCVertex {
    var posAndConcavity: SIMD4<Float>
    var normAndPad: SIMD4<Float>
}

struct RBCInstance {
    var splineInfo: SIMD4<Float>
    var rotInfo: SIMD4<Float>
}

// MARK: - 3D 双凹红细胞轻量程序化网格生成器（8x12 = 192 三角形/颗，高密度零发热）

private enum RBCMeshBuilder {
    static func build(device: MTLDevice, rings: Int = 8, segments: Int = 12) -> (MTLBuffer, MTLBuffer, Int)? {
        var vertices: [RBCVertex] = []
        var indices: [UInt16] = []

        func surfacePoint(phi: Float, theta: Float) -> SIMD3<Float> {
            let r = sin(phi)
            let c = cos(phi)
            let r2 = r * r
            let z = c * (0.207 + 2.003 * r2 - 1.123 * r2 * r2) * 0.56
            return SIMD3<Float>(r * cos(theta), r * sin(theta), z)
        }

        let eps: Float = 0.004
        for i in 0...rings {
            let phi = Float(i) / Float(rings) * .pi
            let r = sin(phi)
            for j in 0...segments {
                let theta = Float(j) / Float(segments) * (.pi * 2.0)
                let p = surfacePoint(phi: phi, theta: theta)
                let pPhi = surfacePoint(phi: min(.pi - 0.001, phi + eps), theta: theta)
                let pTheta = surfacePoint(phi: phi, theta: theta + eps)

                var n = cross(pPhi - p, pTheta - p)
                if simd_length(n) < 1e-6 {
                    n = SIMD3<Float>(0, 0, cos(phi) >= 0 ? 1 : -1)
                } else {
                    n = simd_normalize(n)
                }

                vertices.append(
                    RBCVertex(
                        posAndConcavity: SIMD4<Float>(p.x, p.y, p.z, r),
                        normAndPad: SIMD4<Float>(n.x, n.y, n.z, 0)
                    )
                )
            }
        }

        let stride = segments + 1
        for i in 0..<rings {
            for j in 0..<segments {
                let a = UInt16(i * stride + j)
                let b = UInt16((i + 1) * stride + j)
                let c = UInt16((i + 1) * stride + j + 1)
                let d = UInt16(i * stride + j + 1)
                indices.append(contentsOf: [a, b, d, b, c, d])
            }
        }

        guard let vBuf = device.makeBuffer(
                bytes: vertices,
                length: MemoryLayout<RBCVertex>.stride * vertices.count,
                options: .storageModeShared
              ),
              let iBuf = device.makeBuffer(
                bytes: indices,
                length: MemoryLayout<UInt16>.stride * indices.count,
                options: .storageModeShared
              ) else {
            return nil
        }
        return (vBuf, iBuf, indices.count)
    }
}

// MARK: - Core Metal Renderer (Phase 6.2：离线景深烘焙 + 220 颗致密红细胞 + 双壁高透玻璃管)

final class ProceduralVascularRenderer: NSObject, MTKViewDelegate {
    private let device: MTLDevice
    private let commandQueue: MTLCommandQueue
    private let renderBridge: VascularRenderStateBridge

    private var bgBakePipeline: MTLRenderPipelineState?
    private var bgBokehPipeline: MTLRenderPipelineState?
    private var bgPipeline: MTLRenderPipelineState?
    private var rbcPipeline: MTLRenderPipelineState?
    private var glassPipeline: MTLRenderPipelineState?
    private var depthEnabledState: MTLDepthStencilState?
    private var depthDisabledState: MTLDepthStencilState?

    private var rbcVertexBuffer: MTLBuffer?
    private var rbcIndexBuffer: MTLBuffer?
    private var rbcInstanceBuffer: MTLBuffer?
    private var rbcIndexCount: Int = 0
    private let rbcInstanceCount: Int = 220

    private var fallbackTexture: MTLTexture?
    private var bgCacheTexture: MTLTexture?
    private var bgCacheBakedAspect: Float = -1.0
    private var bgCacheBakedWidth: Int = 0
    private var bgCacheBakedHeight: Int = 0

    // One bounds record + (segments + 1) curve samples; must match kSplineSegs in Metal.
    private let splineSegments: Int = 64
    private var splineData: [SIMD4<Float>] = Array(repeating: .zero, count: 66)
    
    private var lastFrameTime: CFTimeInterval = CACurrentMediaTime()
    private var elapsedTime: Float = 0
    private var flowOffset: Float = 0
    private var smoothEmergence: Float = 0
    private var smoothTier: Float = 0.333
    private var smoothRoughness: Float = 0.35
    private var smoothBulge: Float = 0.78
    private var smoothCurvature: Float = 0.45

    private var lastSeenBeatCounter: UInt32 = 0
    private var livePulseWavePos: Float = 1.5
    private var liveSurgeBoost: Float = 0.0
    private var smoothLivePulse: Float = 0.0
    private var simBeatPhase: Float = 0

    init?(device: MTLDevice, renderBridge: VascularRenderStateBridge) {
        guard let queue = device.makeCommandQueue() else { return nil }
        self.device = device
        self.commandQueue = queue
        self.renderBridge = renderBridge
        super.init()

        buildFallbackTexture()
        buildPipelines()
        buildGeometryAndInstances()
    }

    private func buildFallbackTexture() {
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm,
            width: 1, height: 1, mipmapped: false
        )
        desc.usage = [.shaderRead]
        guard let tex = device.makeTexture(descriptor: desc) else { return }
        var pixel: [UInt8] = [0, 0, 0, 0]
        tex.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: &pixel, bytesPerRow: 4)
        fallbackTexture = tex
    }

    private func buildPipelines() {
        guard let library = device.makeDefaultLibrary() else {
            assertionFailure("Failed to load default Metal library. Ensure VascularShaders.metal is in target.")
            return
        }

        let fullVert = library.makeFunction(name: "fullscreen_vertex")

        let bakeDesc = MTLRenderPipelineDescriptor()
        bakeDesc.vertexFunction = fullVert
        bakeDesc.fragmentFunction = library.makeFunction(name: "vascular_bg_bake_fragment")
        bakeDesc.colorAttachments[0].pixelFormat = .bgra8Unorm
        bgBakePipeline = try? device.makeRenderPipelineState(descriptor: bakeDesc)

        let bokehDesc = MTLRenderPipelineDescriptor()
        bokehDesc.vertexFunction = fullVert
        bokehDesc.fragmentFunction = library.makeFunction(name: "vascular_bg_bokeh_fragment")
        bokehDesc.colorAttachments[0].pixelFormat = .bgra8Unorm
        bgBokehPipeline = try? device.makeRenderPipelineState(descriptor: bokehDesc)

        let bgDesc = MTLRenderPipelineDescriptor()
        bgDesc.vertexFunction = fullVert
        bgDesc.fragmentFunction = library.makeFunction(name: "vascular_background_fragment")
        bgDesc.colorAttachments[0].pixelFormat = .bgra8Unorm
        bgDesc.colorAttachments[0].isBlendingEnabled = true
        bgDesc.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
        bgDesc.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
        bgDesc.colorAttachments[0].sourceAlphaBlendFactor = .one
        bgDesc.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
        bgDesc.depthAttachmentPixelFormat = .depth32Float
        bgPipeline = try? device.makeRenderPipelineState(descriptor: bgDesc)

        let rbcDesc = MTLRenderPipelineDescriptor()
        rbcDesc.vertexFunction = library.makeFunction(name: "rbc_vertex")
        rbcDesc.fragmentFunction = library.makeFunction(name: "rbc_fragment")
        rbcDesc.colorAttachments[0].pixelFormat = .bgra8Unorm
        rbcDesc.colorAttachments[0].isBlendingEnabled = true
        rbcDesc.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
        rbcDesc.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
        rbcDesc.colorAttachments[0].sourceAlphaBlendFactor = .one
        rbcDesc.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
        rbcDesc.depthAttachmentPixelFormat = .depth32Float
        rbcPipeline = try? device.makeRenderPipelineState(descriptor: rbcDesc)

        let glassDesc = MTLRenderPipelineDescriptor()
        glassDesc.vertexFunction = fullVert
        glassDesc.fragmentFunction = library.makeFunction(name: "vascular_glass_wall_fragment")
        glassDesc.colorAttachments[0].pixelFormat = .bgra8Unorm
        glassDesc.colorAttachments[0].isBlendingEnabled = true
        glassDesc.colorAttachments[0].sourceRGBBlendFactor = .one
        glassDesc.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
        glassDesc.colorAttachments[0].sourceAlphaBlendFactor = .one
        glassDesc.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
        glassDesc.depthAttachmentPixelFormat = .depth32Float
        glassPipeline = try? device.makeRenderPipelineState(descriptor: glassDesc)

        let dsEnabled = MTLDepthStencilDescriptor()
        dsEnabled.depthCompareFunction = .less
        dsEnabled.isDepthWriteEnabled = true
        depthEnabledState = device.makeDepthStencilState(descriptor: dsEnabled)

        let dsDisabled = MTLDepthStencilDescriptor()
        dsDisabled.depthCompareFunction = .always
        dsDisabled.isDepthWriteEnabled = false
        depthDisabledState = device.makeDepthStencilState(descriptor: dsDisabled)
    }

    private func buildGeometryAndInstances() {
        if let (vBuf, iBuf, count) = RBCMeshBuilder.build(device: device) {
            rbcVertexBuffer = vBuf
            rbcIndexBuffer = iBuf
            rbcIndexCount = count
        }

        var instances: [RBCInstance] = []
        instances.reserveCapacity(rbcInstanceCount)
        var seed: UInt64 = 2026121706
        func nextFloat() -> Float {
            seed = seed &* 6364136223846793005 &+ 1442695040888963407
            return Float((seed >> 33) & 0xFFFF) / Float(0xFFFF)
        }

        // 构造致密有机的红细胞簇（带轻微自然团簇与层叠景深，少量前景特写大红细胞贴近前壁流过）
        for i in 0..<rbcInstanceCount {
            let baseT = Float(i) / Float(rbcInstanceCount)
            // 叠加轻微流动聚簇，模拟真实层流中的细胞成群推进
            let clusterJitter = sin(baseT * .pi * 8.0) * 0.008 + (nextFloat() - 0.5) * 0.010
            let t = (baseT + clusterJitter + 1.0).truncatingRemainder(dividingBy: 1.0)

            let isHero = (i % 18 == 0)
            let isMid  = (i % 3 == 0) && !isHero

            // 向管轴适度聚合（二次分布），形成饱满连贯的红细胞主流
            let rRaw = nextFloat() * 2.0 - 1.0
            let rCentered = rRaw * (0.45 + 0.55 * abs(rRaw))
            let radial = rCentered * (isHero ? 0.40 : 0.86)

            let depth: Float = isHero
                ? (-0.82 + nextFloat() * 0.25)
                : (isMid ? (-0.45 + nextFloat() * 0.70) : (-0.15 + nextFloat() * 0.90))
            // The microscope lens is a circular macro field: keep most cells small,
            // with only a few foreground cells for depth (avoid oversized cropped RBCs).
            let scale: Float = isHero
                ? (1.12 + nextFloat() * 0.20)
                : (isMid ? (0.84 + nextFloat() * 0.18) : (0.62 + nextFloat() * 0.18))
            let speed: Float = isHero
                ? (0.94 + nextFloat() * 0.20)
                : (0.78 + nextFloat() * 0.36)

            instances.append(
                RBCInstance(
                    splineInfo: SIMD4<Float>(t, radial, depth, scale),
                    rotInfo: SIMD4<Float>(
                        nextFloat() * .pi * 2,
                        nextFloat() * .pi * 2,
                        nextFloat() * .pi * 2,
                        speed
                    )
                )
            )
        }

        rbcInstanceBuffer = device.makeBuffer(
            bytes: instances,
            length: MemoryLayout<RBCInstance>.stride * instances.count,
            options: .storageModeShared
        )
    }

    /// 两段式一次性离线烘焙（Pass 0A 肉质真皮与有机血管 -> Pass 0B 微距光学景深虚化 -> bgCacheTexture），
    /// 仅视口初始化执行 1 次，运行时每帧只做单次纹理采样，零额外发热
    private func bakeBackgroundCapillariesIfNeeded(
        cmd: MTLCommandBuffer,
        drawableW: Float,
        drawableH: Float,
        uniforms: VascularUniforms
    ) {
        let aspect = drawableH / max(drawableW, 1.0)
        let bakeW = max(192, min(420, Int(drawableW * 0.65)))
        let bakeH = max(256, min(900, Int(drawableH * 0.65)))
        // Aspect-only caching left a low-resolution bake behind after a same-ratio
        // device/size transition. Include the actual texture dimensions in the key.
        if bgCacheTexture != nil,
           abs(bgCacheBakedAspect - aspect) < 0.01,
           bgCacheBakedWidth == bakeW,
           bgCacheBakedHeight == bakeH {
            return
        }
        guard let bgBakePipeline, let bgBokehPipeline else { return }
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm,
            width: bakeW,
            height: bakeH,
            mipmapped: false
        )
        desc.usage = [.renderTarget, .shaderRead]
        desc.storageMode = .private

        guard let rawTex = device.makeTexture(descriptor: desc),
              let finalTex = device.makeTexture(descriptor: desc) else { return }

        // Pass 0A: 渲染原始真皮肌理 + 纤细树枝状微血丝 + 有机分叉支脉
        let rpdA = MTLRenderPassDescriptor()
        rpdA.colorAttachments[0].texture = rawTex
        rpdA.colorAttachments[0].loadAction = .clear
        rpdA.colorAttachments[0].storeAction = .store
        rpdA.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)

        if let encA = cmd.makeRenderCommandEncoder(descriptor: rpdA) {
            var uCopy = uniforms
            encA.setRenderPipelineState(bgBakePipeline)
            encA.setFragmentBytes(&uCopy, length: MemoryLayout<VascularUniforms>.stride, index: 0)
            encA.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            encA.endEncoding()
        }

        // Pass 0B: 径向微距光学景深虚化（中心清晰立体、四周奶油虚化 + 电影暗角）
        let rpdB = MTLRenderPassDescriptor()
        rpdB.colorAttachments[0].texture = finalTex
        rpdB.colorAttachments[0].loadAction = .clear
        rpdB.colorAttachments[0].storeAction = .store
        rpdB.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)

        if let encB = cmd.makeRenderCommandEncoder(descriptor: rpdB) {
            var uCopy = uniforms
            encB.setRenderPipelineState(bgBokehPipeline)
            encB.setFragmentBytes(&uCopy, length: MemoryLayout<VascularUniforms>.stride, index: 0)
            encB.setFragmentTexture(rawTex, index: 0)
            encB.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            encB.endEncoding()
        }

        bgCacheTexture = finalTex
        bgCacheBakedAspect = aspect
        bgCacheBakedWidth = bakeW
        bgCacheBakedHeight = bakeH
    }

    private func updateSplineCache(H: Float, curvature: Float) {
        // Exact mirror of the single-segment Bézier in VascularShaders.metal.
        // The 64 samples are only a fast nearest-interval seed; Metal refines against
        // the analytic curve before producing signed distance and wall normals.
        let p0 = SIMD2<Float>(0.07, 0.82 * H)
        let p1 = SIMD2<Float>(0.27, 0.72 * H)
        let p2 = SIMD2<Float>(0.67, 0.25 * H)
        let p3 = SIMD2<Float>(0.93, 0.13 * H)

        func bezier(_ t: Float) -> SIMD2<Float> {
            let u = 1 - t
            return p0 * (u * u * u)
                + p1 * (3 * u * u * t)
                + p2 * (3 * u * t * t)
                + p3 * (t * t * t)
        }
        func derivative(_ t: Float) -> SIMD2<Float> {
            let u = 1 - t
            return (p1 - p0) * (3 * u * u)
                + (p2 - p1) * (6 * u * t)
                + (p3 - p2) * (3 * t * t)
        }

        var minX: Float = .greatestFiniteMagnitude
        var minY: Float = .greatestFiniteMagnitude
        var maxX: Float = -.greatestFiniteMagnitude
        var maxY: Float = -.greatestFiniteMagnitude

        for i in 0...splineSegments {
            let t = Float(i) / Float(splineSegments)
            let point = bezier(t)
            let tangent = derivative(t)
            let tangentLength = max(simd_length(tangent), 1e-5)
            splineData[i + 1] = SIMD4<Float>(
                point.x, point.y,
                tangent.x / tangentLength,
                tangent.y / tangentLength
            )
            minX = min(minX, point.x)
            minY = min(minY, point.y)
            maxX = max(maxX, point.x)
            maxY = max(maxY, point.y)
        }

        // Include the vessel radius, glass edge and the wider soft shadow footprint.
        let pad: Float = 0.32
        splineData[0] = SIMD4<Float>(minX - pad, minY - pad, maxX + pad, maxY + pad)
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    func draw(in view: MTKView) {
        guard let drawable = view.currentDrawable,
              let rpd = view.currentRenderPassDescriptor,
              let cmd = commandQueue.makeCommandBuffer(),
              let bgPipeline, let rbcPipeline, let glassPipeline else {
            return
        }

        let now = CACurrentMediaTime()
        let dt = Float(min(max(now - lastFrameTime, 1.0 / 120.0), 0.06))
        lastFrameTime = now
        elapsedTime += dt

        let snap = renderBridge.read()

        let emergeRate: Float = snap.targetEmergence > smoothEmergence ? 1.8 : 3.2
        smoothEmergence += (snap.targetEmergence - smoothEmergence) * min(1.0, dt * emergeRate)
        let styleRate = min(1.0, dt * 1.4)
        smoothTier      += (snap.visualTier - smoothTier) * styleRate
        smoothRoughness += (snap.wallRoughness - smoothRoughness) * styleRate
        smoothBulge     += (snap.bulgeAmplitude - smoothBulge) * styleRate
        smoothCurvature += (snap.vesselCurvature - smoothCurvature) * styleRate

        let pulseVal: Float
        let pulseWavePos: Float
        let systolicSurge: Float

        if snap.useLivePPGDrive && !snap.useSimulatedFinger {
            if snap.beatTriggerCounter != lastSeenBeatCounter {
                lastSeenBeatCounter = snap.beatTriggerCounter
                livePulseWavePos = -0.10
                liveSurgeBoost = 1.0
            }

            let waveSpeed: Float = lerpFloat(1.35, 1.95, smoothTier)
            livePulseWavePos = min(1.5, livePulseWavePos + dt * waveSpeed)
            liveSurgeBoost = max(0.0, liveSurgeBoost * exp(-dt * 4.2))
            smoothLivePulse += (snap.livePulseValue - smoothLivePulse) * min(1.0, dt * 16.0)

            pulseVal = max(smoothLivePulse, liveSurgeBoost * 0.85)
            pulseWavePos = livePulseWavePos
            systolicSurge = max(liveSurgeBoost, smoothLivePulse * 0.65)
        } else {
            let beatsPerSec = max(snap.bpm, 40.0) / 60.0
            simBeatPhase = (simBeatPhase + dt * beatsPerSec).truncatingRemainder(dividingBy: 1.0)
            let systolicPeak = exp(-pow((simBeatPhase - 0.14) / 0.085, 2.0))
            let dicroticWave = 0.32 * exp(-pow((simBeatPhase - 0.40) / 0.11, 2.0))
            pulseVal = min(1.0, systolicPeak + dicroticWave)
            pulseWavePos = -0.15 + simBeatPhase * 1.35
            systolicSurge = systolicPeak
        }

        let baseSpeed: Float = 0.28
        let surgeSpeed: Float = 0.96 * systolicSurge
        let sqiDamping = lerpFloat(0.45, 1.0, snap.signalConfidence)
        flowOffset += dt * (baseSpeed + surgeSpeed) * sqiDamping * max(0.08, smoothEmergence)

        let drawableSize = view.drawableSize
        let w = Float(max(drawableSize.width, 1))
        let h = Float(max(drawableSize.height, 1))
        let invAspect = h / w

        var uniforms = VascularUniforms(
            screenInfo: SIMD4<Float>(w, h, invAspect, elapsedTime),
            flowInfo: SIMD4<Float>(smoothEmergence, pulseVal, pulseWavePos, flowOffset),
            fingerInfo: SIMD4<Float>(
                snap.fingerPresence,
                snap.cameraRedGlow,
                0.0,
                snap.signalConfidence
            ),
            styleInfo: SIMD4<Float>(smoothTier, smoothRoughness, smoothBulge, smoothCurvature),
            cameraInfo: SIMD4<Float>(
                0.0, 0.0,
                snap.evmIntensity,
                snap.useSimulatedFinger ? 1.0 : 0.0
            )
        )

        bakeBackgroundCapillariesIfNeeded(cmd: cmd, drawableW: w, drawableH: h, uniforms: uniforms)
        updateSplineCache(H: invAspect, curvature: smoothCurvature)

        let cpuEncodeStart = CACurrentMediaTime()
        guard let encoder = cmd.makeRenderCommandEncoder(descriptor: rpd) else { return }
        let boundBgTex = bgCacheTexture ?? fallbackTexture
        let splineByteLen = MemoryLayout<SIMD4<Float>>.stride * splineData.count

        // Pass 1: 景深烘焙皮下真皮 + 温暖琥珀透光 S 动脉管腔
        encoder.setRenderPipelineState(bgPipeline)
        if let depthDisabledState { encoder.setDepthStencilState(depthDisabledState) }
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<VascularUniforms>.stride, index: 0)
        encoder.setFragmentBytes(&splineData, length: splineByteLen, index: 1)
        if let boundBgTex { encoder.setFragmentTexture(boundBgTex, index: 0) }
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)

        // Pass 2: 220 颗致密晶莹 3D 双凹红细胞
        if smoothEmergence > 0.05,
           let vBuf = rbcVertexBuffer,
           let iBuf = rbcIndexBuffer,
           let instBuf = rbcInstanceBuffer {
            encoder.setRenderPipelineState(rbcPipeline)
            if let depthEnabledState { encoder.setDepthStencilState(depthEnabledState) }
            encoder.setVertexBuffer(vBuf, offset: 0, index: 0)
            encoder.setVertexBuffer(instBuf, offset: 0, index: 1)
            encoder.setVertexBytes(&uniforms, length: MemoryLayout<VascularUniforms>.stride, index: 2)
            encoder.setFragmentBytes(&uniforms, length: MemoryLayout<VascularUniforms>.stride, index: 0)
            encoder.drawIndexedPrimitives(
                type: .triangle,
                indexCount: rbcIndexCount,
                indexType: .uint16,
                indexBuffer: iBuf,
                indexBufferOffset: 0,
                instanceCount: min(rbcInstanceCount, max(24, snap.activeRBCInstanceCount))
            )
        }

        // Pass 3: 前景双壁高透玻璃内皮管壁（丝滑湿润高光带 + 包围盒早退）
        if smoothEmergence > 0.02 {
            encoder.setRenderPipelineState(glassPipeline)
            if let depthDisabledState { encoder.setDepthStencilState(depthDisabledState) }
            encoder.setFragmentBytes(&uniforms, length: MemoryLayout<VascularUniforms>.stride, index: 0)
            encoder.setFragmentBytes(&splineData, length: splineByteLen, index: 1)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        }

        encoder.endEncoding()
        let cpuEncodeMs = (CACurrentMediaTime() - cpuEncodeStart) * 1000.0
        let frameIntervalMs = Double(dt) * 1000.0
        cmd.addCompletedHandler { buffer in
            SystemTelemetryMonitor.shared.recordRenderFrame(
                cpuEncodeMs: cpuEncodeMs,
                renderIntervalMs: frameIntervalMs,
                gpuStartTime: buffer.gpuStartTime,
                gpuEndTime: buffer.gpuEndTime
            )
        }
        cmd.present(drawable)
        cmd.commit()
    }
}

private func lerpFloat(_ a: Float, _ b: Float, _ t: Float) -> Float {
    a + (b - a) * min(max(t, 0), 1)
}

// MARK: - SwiftUI Bridge（透明 MTKView，零开销透出底层全屏实时相机）

struct ProceduralVascularMetalView: UIViewRepresentable {
    let device: MTLDevice?
    let renderBridge: VascularRenderStateBridge
    let thermalProfile: ThermalRenderProfile
    let isPaused: Bool

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeUIView(context: Context) -> MTKView {
        let view = MTKView()
        view.device = device ?? MTLCreateSystemDefaultDevice()
        view.colorPixelFormat = .bgra8Unorm
        view.depthStencilPixelFormat = .depth32Float
        view.clearColor = MTLClearColor(red: 0.0, green: 0.0, blue: 0.0, alpha: 0.0)
        view.clearDepth = 1.0
        view.isOpaque = false
        view.layer.isOpaque = false
        view.backgroundColor = .clear
        view.isPaused = isPaused
        view.enableSetNeedsDisplay = false
        applyThermalProfile(to: view)

        if let dev = view.device,
           let renderer = ProceduralVascularRenderer(
            device: dev,
            renderBridge: renderBridge
           ) {
            context.coordinator.renderer = renderer
            view.delegate = renderer
        }
        return view
    }

    func updateUIView(_ uiView: MTKView, context: Context) {
        if uiView.isPaused != isPaused {
            uiView.isPaused = isPaused
        }
        applyThermalProfile(to: uiView)
    }

    private func applyThermalProfile(to view: MTKView) {
        if view.preferredFramesPerSecond != thermalProfile.preferredFPS {
            view.preferredFramesPerSecond = thermalProfile.preferredFPS
        }
        let targetScale = min(UIScreen.main.scale, thermalProfile.maxContentScale)
        if abs(view.contentScaleFactor - targetScale) > 0.05 {
            view.contentScaleFactor = targetScale
        }
    }

    final class Coordinator {
        var renderer: ProceduralVascularRenderer?
    }
}
