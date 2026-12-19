#include <metal_stdlib>
using namespace metal;

// Phase 6.2 电影级微距皮下光学透视着色器（消除龟裂网纹 + 离线景深虚化 + 高透双壁玻璃动脉 + 致密晶莹红细胞）
struct VascularUniforms {
    float4 screenInfo; // x: width, y: height, z: invAspect (H/W), w: time
    float4 flowInfo;   // x: emergence (0..1), y: pulseEnvelope (0..1), z: pulseWavePos, w: flowOffset
    float4 fingerInfo; // x: skinPresence (0..1), y: cameraRedGlow, z: reserved, w: signalConfidence
    float4 styleInfo;  // x: visualTier (0..1), y: wallRoughness, z: bulgeAmplitude, w: vesselCurvature
    float4 cameraInfo; // x: reserved, y: reserved, z: evmIntensity, w: simulatedMode
};

constant int kSplineSegs = 64;
constant float kPi = 3.14159265359;

struct RBCVertex {
    float4 posAndConcavity; // xyz: local 3D pos, w: 0 center .. 1 rim
    float4 normAndPad;      // xyz: local outward normal
};

struct RBCInstance {
    float4 splineInfo; // x: t (0..1), y: radialOffset (-1..1), z: depthOffset (-1..1), w: baseScale
    float4 rotInfo;    // x: rotX, y: rotY, z: rotZ, w: speedMul
};

struct FullscreenOut {
    float4 position [[position]];
    float2 uv;
};

struct RBCFragIn {
    float4 position [[position]];
    float3 worldNormal;
    float3 viewPos;
    float  concavity;
    float  depthFactor;
    float  tParam;
    float  visibility;
};

// MARK: - 主干 S 形皮下动脉几何（精确对齐目标图大气构图）

// MARK: - 主干中心线：单段三次 Bézier，避免分段连接处的曲率突变
// CPU 缓存、红细胞实例和像素距离场必须共用这组控制点。
inline float2 evalMainArteryPos(float t, float H, float curvature) {
    const float2 p0 = float2(0.07, 0.82 * H);
    const float2 p1 = float2(0.27, 0.72 * H);
    const float2 p2 = float2(0.67, 0.25 * H);
    const float2 p3 = float2(0.93, 0.13 * H);

    float u = clamp(t, 0.0, 1.0);
    float v = 1.0 - u;
    return p0 * (v * v * v)
         + p1 * (3.0 * v * v * u)
         + p2 * (3.0 * v * u * u)
         + p3 * (u * u * u);
}

inline float2 evalMainArteryDeriv(float t, float H, float curvature) {
    const float2 p0 = float2(0.07, 0.82 * H);
    const float2 p1 = float2(0.27, 0.72 * H);
    const float2 p2 = float2(0.67, 0.25 * H);
    const float2 p3 = float2(0.93, 0.13 * H);

    float u = clamp(t, 0.0, 1.0);
    float v = 1.0 - u;
    return 3.0 * v * v * (p1 - p0)
         + 6.0 * v * u * (p2 - p1)
         + 3.0 * u * u * (p3 - p2);
}

inline float2 evalMainArterySecondDeriv(float t, float H) {
    const float2 p0 = float2(0.07, 0.82 * H);
    const float2 p1 = float2(0.27, 0.72 * H);
    const float2 p2 = float2(0.67, 0.25 * H);
    const float2 p3 = float2(0.93, 0.13 * H);

    float u = clamp(t, 0.0, 1.0);
    return 6.0 * (1.0 - u) * (p2 - 2.0 * p1 + p0)
         + 6.0 * u * (p3 - 2.0 * p2 + p1);
}

// 更饱满大气的微距管径：右上柔和切入 -> 中段优雅舒展 -> 左下前景微距放大 + 实测收缩期鼓包波
inline float evalVesselRadius(float t, float pulseWavePos, float bulgeAmp) {
    float baseR = mix(0.148, 0.105, smoothstep(0.05, 0.92, t));
    float pulseBell = exp(-pow((t - pulseWavePos) / 0.145, 2.0));
    float dilation = 1.0 + pulseBell * bulgeAmp * 0.095 * smoothstep(0.04, 0.20, t);
    return baseR * dilation;
}

// 两端皮下深度雾化：右上隐入深层暗影，左下在 BPM 后方柔和沉入暗幕
inline float evalSubsurfaceEndFade(float t) {
    float topFade = smoothstep(0.00, 0.14, t);
    float bottomFade = (1.0 - smoothstep(0.83, 1.00, t));
    return topFade * bottomFade;
}

inline float2 evalBezier(float2 p0, float2 p1, float2 p2, float2 p3, float t) {
    float u = 1.0 - t;
    float tt = t * t;
    float uu = u * u;
    return (uu * u) * p0 + (3.0 * uu * t) * p1 + (3.0 * u * tt) * p2 + (tt * t) * p3;
}

inline float hash21(float2 p) {
    p = fract(p * float2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

inline float valueNoise(float2 p) {
    float2 i = floor(p);
    float2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + float2(1.0, 0.0));
    float c = hash21(i + float2(0.0, 1.0));
    float d = hash21(i + float2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

inline float fbm2(float2 p) {
    float v = 0.62 * valueNoise(p);
    v += 0.38 * valueNoise(p * 2.06 + float2(17.1, 31.7));
    return v;
}

inline float fbm4(float2 p) {
    float v = 0.0;
    float a = 0.5;
    for (int i = 0; i < 4; ++i) {
        v += a * valueNoise(p);
        p = p * 2.03 + float2(17.1, 31.7);
        a *= 0.5;
    }
    return v;
}

inline float distToSegmentSq(float2 p, float2 a, float2 b, thread float &segT) {
    float2 pa = p - a;
    float2 ba = b - a;
    segT = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    float2 diff = pa - ba * segT;
    return dot(diff, diff);
}

// 离线烘焙专用：柔和嵌肤型有机分支血管（带自然弯曲域扭曲、柔和皮下红散射晕与温润湿高光，告别生硬针状红线）
inline void evalSoftOrganicBranch(
    float2 p,
    float2 b0, float2 b1, float2 b2, float2 b3,
    float baseWidth,
    float focusSharpness,
    float opacity,
    thread float3 &color
) {
    // 施加低频 + 中频有机扭曲，使支脉呈自然生物蜿蜒形态
    float2 w1 = float2(fbm2(p * 3.1) - 0.5, fbm2(p * 3.1 + float2(13.7, 6.9)) - 0.5) * 0.040;
    float2 w2 = float2(fbm2(p * 8.5 + 4.1) - 0.5, fbm2(p * 8.5 + 9.2) - 0.5) * 0.010;
    float2 pw = p + w1 + w2;

    float minDSq = 1e5;
    float bestT = 0.0;
    float bestSign = 1.0;
    float2 prev = b0;
    for (int i = 1; i <= 14; ++i) {
        float t = float(i) / 14.0;
        float2 cur = evalBezier(b0, b1, b2, b3, t);
        float st = 0.0;
        float dSq = distToSegmentSq(pw, prev, cur, st);
        if (dSq < minDSq) {
            minDSq = dSq;
            bestT = mix(float(i - 1) / 14.0, t, st);
            float2 seg = cur - prev;
            float2 rel = pw - mix(prev, cur, st);
            bestSign = (seg.x * rel.y - seg.y * rel.x) >= 0.0 ? 1.0 : -1.0;
        }
        prev = cur;
    }

    float minD = sqrt(minDSq);
    // 自然的近粗远细锥度（根部丰满，末端柔和消融进真皮）
    float w = baseWidth * mix(1.25, 0.26, pow(bestT, 0.85));
    float endFade = smoothstep(0.0, 0.06, bestT) * (1.0 - smoothstep(0.82, 1.0, bestT));

    // 1. 宽柔的嵌入式真皮阴影槽（让血管真正长在肉里，而非浮贴表面）
    float softShadow = exp(-pow(minD / max(w * (3.0 - focusSharpness * 0.9), 0.004), 1.6)) * endFade;
    color *= (1.0 - softShadow * (0.28 + 0.14 * focusSharpness) * opacity);

    // 2. 半透明湿润皮下血管体（边缘始终保留皮下散射柔边，绝不生硬锯齿）
    float edgeBlur = mix(w * 1.9, w * 0.52, focusSharpness);
    float body = (1.0 - smoothstep(max(0.0, w - edgeBlur * 0.45), w + edgeBlur, minD)) * endFade;
    if (body > 0.002) {
        float radNorm = clamp((minD * bestSign) / max(w, 1e-4), -1.0, 1.0);
        float zCyl = sqrt(max(0.0, 1.0 - radNorm * radNorm));
        // 温润柔光脊，不刺眼
        float spec = exp(-pow((radNorm + 0.36) / 0.34, 2.0)) * focusSharpness * 0.36;

        float3 deepCol = float3(0.28, 0.022, 0.022);
        float3 litCol  = float3(0.74, 0.105, 0.075);
        float3 vCol    = mix(deepCol, litCol, pow(zCyl, 0.85)) + float3(1.0, 0.68, 0.58) * spec;
        // 与真皮底色柔和次表面融色
        vCol = mix(color * 0.62 + float3(0.16, 0.02, 0.02), vCol, 0.55 + 0.40 * focusSharpness);
        color = mix(color, vCol, body * (0.50 + 0.36 * focusSharpness) * opacity);
    }
}

struct SplineHit {
    float dist;
    float signedDist;
    float t;
    bool  insideBounds;
};

inline SplineHit queryMainSplineFast(float2 p, constant float4 *splineData, float H) {
    float4 bounds = splineData[0];
    SplineHit hit;
    if (p.x < bounds.x || p.x > bounds.z || p.y < bounds.y || p.y > bounds.w) {
        hit.dist = 10.0;
        hit.signedDist = 10.0;
        hit.t = 0.0;
        hit.insideBounds = false;
        return hit;
    }

    // 先用 CPU 预采样折线定位最近区间；它只负责提供 Newton 初值，不参与最终轮廓距离。
    float bestDistSq = 1e5;
    float bestT = 0.0;
    float2 prevPt = splineData[1].xy;
    for (int i = 1; i <= kSplineSegs; ++i) {
        float2 curPt = splineData[i + 1].xy;
        float segT = 0.0;
        float dSq = distToSegmentSq(p, prevPt, curPt, segT);
        if (dSq < bestDistSq) {
            bestDistSq = dSq;
            bestT = (float(i - 1) + segT) / float(kSplineSegs);
        }
        prevPt = curPt;
    }

    // 在真实 Bézier 曲线上求最近点：消除折线段法线跳变导致的拐弯折痕。
    float t = clamp(bestT, 0.0, 1.0);
    for (int iteration = 0; iteration < 3; ++iteration) {
        float2 c = evalMainArteryPos(t, H, 0.0);
        float2 d1 = evalMainArteryDeriv(t, H, 0.0);
        float2 d2 = evalMainArterySecondDeriv(t, H);
        float2 offset = c - p;
        float denominator = dot(d1, d1) + dot(offset, d2);
        if (abs(denominator) < 1e-5) {
            break;
        }
        float step = clamp(dot(offset, d1) / denominator, -0.025, 0.025);
        t = clamp(t - step, 0.0, 1.0);
    }

    float2 closest = evalMainArteryPos(t, H, 0.0);
    float2 tangent = evalMainArteryDeriv(t, H, 0.0);
    float tangentLength = max(length(tangent), 1e-5);
    tangent /= tangentLength;
    float2 relative = p - closest;
    float distance = length(relative);
    float side = (tangent.x * relative.y - tangent.y * relative.x) >= 0.0 ? 1.0 : -1.0;

    hit.dist = distance;
    hit.signedDist = distance * side;
    hit.t = t;
    hit.insideBounds = true;
    return hit;
}

// MARK: - 通用全屏三角形顶点着色器

vertex FullscreenOut fullscreen_vertex(uint vid [[vertex_id]]) {
    float2 positions[3] = {
        float2(-1.0,  1.0),
        float2( 3.0,  1.0),
        float2(-1.0, -3.0)
    };
    float2 uvs[3] = {
        float2(0.0, 0.0),
        float2(2.0, 0.0),
        float2(0.0, 2.0)
    };
    FullscreenOut out;
    out.position = float4(positions[vid], 0.0, 1.0);
    out.uv = uvs[vid];
    return out;
}

// MARK: - Pass 0A（仅初始化烘焙 1 次）：柔和肉质真皮 + 纤细树枝状微血丝 + 有机分叉支脉（彻底无 Voronoi 龟裂网）

fragment float4 vascular_bg_bake_fragment(
    FullscreenOut in [[stage_in]],
    constant VascularUniforms &u [[buffer(0)]]
) {
    float H = u.screenInfo.z;
    float2 p = float2(in.uv.x, in.uv.y * H);

    // 1. 电影级透射光场：左中暖琥珀珊瑚背光核 (0.37, 0.43) + 右下隐约深红暖晕 + 深邃烟熏暗红边
    float2 spotDelta = (in.uv - float2(0.37, 0.43)) * float2(1.18, 0.94);
    float spotDist = length(spotDelta);
    float centerLight = exp(-pow(spotDist / 0.44, 2.0));
    float midGlow     = exp(-pow(spotDist / 0.82, 2.0));

    float rightLobe = exp(-pow(length((in.uv - float2(0.84, 0.74)) * float2(1.35, 1.05)) / 0.45, 2.0)) * 0.36;

    // 2. 柔润肉质真皮浮雕（完全使用多尺度域扭曲 fBm，告别龟裂多边形！）
    float2 warp = float2(
        fbm4(p * 2.3),
        fbm4(p * 2.3 + float2(8.7, 14.3))
    ) * 0.32;

    float softFold = fbm4(p * 3.4 + warp * 0.75);
    float velvety  = fbm4(p * 12.5 + warp * 1.9);

    // 温和的 3D 肉质起伏法线明暗（天鹅绒质感，不粗糙、不龟裂）
    float eps = 0.009;
    float hDx = fbm4((p + float2(eps, 0.0)) * 4.8 + warp * 1.1) - fbm4((p - float2(eps, 0.0)) * 4.8 + warp * 1.1);
    float hDy = fbm4((p + float2(0.0, eps)) * 4.8 + warp * 1.1) - fbm4((p - float2(0.0, eps)) * 4.8 + warp * 1.1);
    float reliefShade = clamp(0.92 + (-hDx * 1.75 - hDy * 1.95), 0.64, 1.32);

    // 纤细破碎的树枝状毛细微血丝（仅在背光清晰的局部若隐若现，绝不形成封闭格子！）
    float ridgeA = abs(fbm4(p * 7.2 + warp * 3.6) * 2.0 - 1.0);
    float ridgeB = abs(fbm4(p * 15.0 + float2(-warp.y, warp.x) * 3.0 + float2(5.1, 2.7)) * 2.0 - 1.0);
    float breakMask = smoothstep(0.34, 0.72, fbm2(p * 4.2 + float2(2.3, 7.9)));
    float hairVeinA = (1.0 - smoothstep(0.010, 0.095, ridgeA)) * breakMask;
    float hairVeinB = (1.0 - smoothstep(0.008, 0.075, ridgeB)) * (0.35 + 0.65 * breakMask);

    // 对齐目标图的电影暗红暖调色板（避免俗气大红，偏醇厚酒红 + 暖珊瑚桃背光）
    float3 darkMahogany = float3(0.036, 0.012, 0.013);
    float3 deepBurgundy = float3(0.37,  0.056, 0.044);
    float3 warmCoral    = float3(0.98,  0.40,  0.23);

    float3 col = mix(darkMahogany, deepBurgundy, pow(midGlow, 1.18));
    col += deepBurgundy * rightLobe * 0.72;
    col = mix(col, warmCoral, pow(centerLight, 1.32) * (0.56 + 0.44 * softFold));
    col *= reliefShade * (0.86 + 0.24 * velvety);

    // 柔和压入纤细毛细血丝
    float veinFocus = (1.0 - smoothstep(0.14, 0.74, spotDist));
    float3 microVeinCol = float3(0.42, 0.038, 0.035);
    col = mix(col, microVeinCol, clamp((hairVeinA * 0.42 + hairVeinB * 0.24) * veinFocus, 0.0, 0.56));

    // 3. 远景深层虚化血管树（自然沉在四周暗红景深里）
    evalSoftOrganicBranch(p,
        float2(0.05, 0.07 * H), float2(0.22, 0.19 * H), float2(0.35, 0.27 * H), float2(0.50, 0.34 * H),
        0.024, 0.22, 0.56, col);
    evalSoftOrganicBranch(p,
        float2(1.06, 0.28 * H), float2(0.84, 0.35 * H), float2(0.72, 0.43 * H), float2(0.58, 0.51 * H),
        0.018, 0.30, 0.62, col);
    evalSoftOrganicBranch(p,
        float2(1.08, 0.52 * H), float2(0.87, 0.48 * H), float2(0.76, 0.57 * H), float2(0.66, 0.68 * H),
        0.015, 0.34, 0.60, col);
    evalSoftOrganicBranch(p,
        float2(0.92, 0.88 * H), float2(0.78, 0.75 * H), float2(0.68, 0.68 * H), float2(0.56, 0.62 * H),
        0.017, 0.26, 0.54, col);

    // 4. 中景左中柔和有机分叉支脉（对齐目标图左侧温润嵌入肉里的分叉血管 + 次级微支）
    evalSoftOrganicBranch(p,
        float2(-0.08, 0.43 * H), float2(0.14, 0.46 * H), float2(0.31, 0.51 * H), float2(0.51, 0.58 * H),
        0.022, 0.68, 0.90, col);
    evalSoftOrganicBranch(p,
        float2(0.10, 0.47 * H), float2(0.22, 0.49 * H), float2(0.33, 0.55 * H), float2(0.44, 0.64 * H),
        0.014, 0.62, 0.80, col);
    evalSoftOrganicBranch(p,
        float2(-0.06, 0.59 * H), float2(0.13, 0.55 * H), float2(0.26, 0.53 * H), float2(0.39, 0.56 * H),
        0.013, 0.52, 0.72, col);
    evalSoftOrganicBranch(p,
        float2(0.34, 0.45 * H), float2(0.38, 0.39 * H), float2(0.41, 0.34 * H), float2(0.44, 0.29 * H),
        0.008, 0.55, 0.64, col);

    return float4(clamp(col, 0.0, 1.0), clamp(centerLight, 0.0, 1.0));
}

// MARK: - Pass 0B（仅初始化执行 1 次）：径向微距光学景深虚化（Bokeh DOF）+ 电影烟熏暗角

fragment float4 vascular_bg_bokeh_fragment(
    FullscreenOut in [[stage_in]],
    constant VascularUniforms &u [[buffer(0)]],
    texture2d<float> rawBakeTex [[texture(0)]]
) {
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);

    float2 uv = in.uv;
    // 焦平面中心在左中偏上 (0.40, 0.45)，越往边缘虚化半径越大，模拟微距浅景深镜头
    float focalDist = length((uv - float2(0.40, 0.45)) * float2(1.15, 0.92));
    float blurAmt = smoothstep(0.18, 0.86, focalDist);
    float radius = mix(0.0018, 0.0145, blurAmt);

    float2 aspectScale = float2(1.0, 1.0 / max(u.screenInfo.z, 1.0));
    float4 acc = rawBakeTex.sample(s, uv) * 0.24;

    // 12 采样圆环高斯虚化核（仅启动烘焙运行 1 次，0 实时开销！）
    const float2 offsets[12] = {
        float2( 1.0,  0.0), float2(-1.0,  0.0), float2( 0.0,  1.0), float2( 0.0, -1.0),
        float2( 0.707,  0.707), float2(-0.707,  0.707), float2( 0.707, -0.707), float2(-0.707, -0.707),
        float2( 0.45,  0.22), float2(-0.45, -0.22), float2(-0.22,  0.45), float2( 0.22, -0.45)
    };
    const float weights[12] = {
        0.060, 0.060, 0.060, 0.060,
        0.055, 0.055, 0.055, 0.055,
        0.075, 0.075, 0.075, 0.075
    };

    for (int i = 0; i < 12; ++i) {
        acc += rawBakeTex.sample(s, uv + offsets[i] * radius * aspectScale) * weights[i];
    }

    float3 col = acc.rgb;
    float centerLight = acc.a;

    // 电影感柔和烟熏暗角（顶部、底部与四周自然沉入深暗红黑，无缝承接 HUD）
    float topDark    = (1.0 - smoothstep(0.0, 0.24, uv.y));
    float bottomDark = smoothstep(0.67, 0.96, uv.y);
    float sideDark   = smoothstep(0.32, 0.96, length((uv - float2(0.48, 0.46)) * float2(1.32, 0.94)));
    float darkFactor = clamp(max(max(topDark * 0.80, bottomDark * 0.94), sideDark * 0.78), 0.0, 0.95);

    col = mix(col, float3(0.024, 0.008, 0.010), darkFactor);

    return float4(clamp(col, 0.0, 1.0), clamp(centerLight, 0.0, 1.0));
}

// MARK: - Pass 1：实时融肤皮下背景 + 温暖透光琥珀红 S 动脉管腔（单次纹理采样）

fragment float4 vascular_background_fragment(
    FullscreenOut in [[stage_in]],
    constant VascularUniforms &u [[buffer(0)]],
    constant float4 *splineData [[buffer(1)]],
    texture2d<float> bgBakeTex [[texture(0)]]
) {
    constexpr sampler bgSampler(coord::normalized, address::clamp_to_edge, filter::linear);

    float emergence = u.flowInfo.x;
    bool isSimulated = u.cameraInfo.w > 0.5;

    if (!isSimulated && emergence <= 0.005) {
        return float4(0.0);
    }

    float H = u.screenInfo.z;
    float pulse = u.flowInfo.y;
    float flowOffset = u.flowInfo.w;
    float2 p = float2(in.uv.x, in.uv.y * H);

    float4 baked = bgBakeTex.sample(bgSampler, in.uv);
    float3 dermalRGB = baked.rgb;
    float centerLight = baked.a;

    float dermalVis = isSimulated ? 1.0 : smoothstep(0.0, 0.75, emergence);
    float glowMod = mix(0.88, 1.14, u.fingerInfo.y);
    float pulseBreath = 1.0 + pulse * (0.08 + 0.16 * centerLight);
    float3 outRGB = dermalRGB * glowMod * pulseBreath;

    // 四周 0.96 牢牢锁住电影暗房，中心 0.82 保留底层真实相机 + PulseAmplifier 脉动透光
    float outAlpha = isSimulated ? 1.0 : (mix(0.96, 0.82, centerLight) * dermalVis);

    SplineHit hit = queryMainSplineFast(p, splineData, H);
    if (hit.insideBounds && emergence > 0.02) {
        float vesselR = evalVesselRadius(hit.t, u.flowInfo.z, u.styleInfo.z);
        float dVessel = hit.dist - vesselR;
        float endFade = evalSubsurfaceEndFade(hit.t);

        float growFront = emergence * 1.18;
        float vesselReveal = (1.0 - smoothstep(growFront - 0.16, growFront + 0.06, hit.t))
                           * smoothstep(0.02, 0.22, emergence)
                           * endFade;

        // 管体外部柔和嵌入式投影，强化透明管体“悬浮于真皮浅层”的立体纵深
        if (dVessel >= -0.015 && dVessel < 0.15 && vesselReveal > 0.01) {
            float sh = exp(-max(dVessel, 0.0) * 16.0) * vesselReveal;
            outRGB *= (1.0 - sh * 0.50);
            outAlpha = max(outAlpha, sh * 0.84 * dermalVis);
        }

        // 管腔内部透光琥珀红血浆（明亮背光纵深，彻底告别泥暗发灰！）
        if (dVessel < 0.014 && vesselReveal > 0.01) {
            float insideMask = (1.0 - smoothstep(-0.014, 0.010, dVessel)) * vesselReveal;
            float radialNorm = clamp(hit.signedDist / max(vesselR, 0.001), -1.0, 1.0);
            float zDepth = sqrt(max(0.0, 1.0 - radialNorm * radialNorm));

            float2 flowUV1 = float2(hit.t * 15.0 - flowOffset * 1.95, radialNorm * 3.5);
            float2 flowUV2 = float2(hit.t * 26.0 - flowOffset * 2.85, radialNorm * 5.8 + 1.9);
            float corpuscles = fbm2(flowUV1) * 0.62 + fbm2(flowUV2) * 0.45;
            float microDepth = smoothstep(0.42, 0.86, corpuscles);

            float tier = u.styleInfo.x;
            // 管腔贴壁偏酒红暗影，中心透出明亮炽暖的琥珀橙红背光（对齐目标图管内透亮感！）
            float3 edgeRuby   = mix(float3(0.40, 0.018, 0.026), float3(0.30, 0.014, 0.024), tier);
            float3 coreAmber  = mix(float3(0.94, 0.13,  0.095), float3(0.78, 0.095, 0.085), tier);
            // 中上段焦点区额外叠加一抹皮下暖橙透射背光
            float midBacklit  = exp(-pow((hit.t - 0.44) / 0.28, 2.0)) * 0.48;
            float3 coreLit    = coreAmber + float3(0.72, 0.18, 0.12) * (centerLight * 0.24 + midBacklit * 0.55);

            float pulseWave = 1.0 + pulse * 0.26 * exp(-pow((hit.t - u.flowInfo.z) / 0.20, 2.0));
            float3 plasma = mix(edgeRuby, coreLit, pow(zDepth, 1.05) * (0.64 + 0.36 * microDepth)) * pulseWave;

            // 管心略微透出下方真实皮下暖光，增强真实玻璃管体通透度
            float lumenMix = insideMask * mix(0.84, 0.72, centerLight * zDepth);
            outRGB = mix(outRGB, plasma, lumenMix);
            outAlpha = max(outAlpha, insideMask * 0.90);
        }
    }

    return float4(outRGB, outAlpha);
}

// MARK: - Pass 2：220 颗致密晶莹 3D 双凹红细胞流（饱满猩红 + 湿润高光 + 前景特写）

inline float3x3 rotationXYZ(float3 a) {
    float cx = cos(a.x), sx = sin(a.x);
    float cy = cos(a.y), sy = sin(a.y);
    float cz = cos(a.z), sz = sin(a.z);

    float3x3 rx = float3x3(float3(1, 0, 0), float3(0, cx, -sx), float3(0, sx, cx));
    float3x3 ry = float3x3(float3(cy, 0, sy), float3(0, 1, 0), float3(-sy, 0, cy));
    float3x3 rz = float3x3(float3(cz, -sz, 0), float3(sz, cz, 0), float3(0, 0, 1));
    return rz * ry * rx;
}

vertex RBCFragIn rbc_vertex(
    const device RBCVertex *vertices [[buffer(0)]],
    const device RBCInstance *instances [[buffer(1)]],
    constant VascularUniforms &u [[buffer(2)]],
    uint vid [[vertex_id]],
    uint iid [[instance_id]]
) {
    RBCVertex v = vertices[vid];
    RBCInstance inst = instances[iid];

    float H = u.screenInfo.z;
    float time = u.screenInfo.w;
    float emergence = u.flowInfo.x;
    float flowOffset = u.flowInfo.w;

    float t = fract(inst.splineInfo.x + flowOffset * inst.rotInfo.w * 0.22);

    float2 center2D = evalMainArteryPos(t, H, u.styleInfo.w);
    float2 tangent = normalize(evalMainArteryDeriv(t, H, u.styleInfo.w));
    float2 normal2D = float2(-tangent.y, tangent.x);

    float vesselR = evalVesselRadius(t, u.flowInfo.z, u.styleInfo.z);
    // 适度向管轴中心聚集形成饱满成簇的红细胞流，避免贴壁零散漂浮
    float radial = inst.splineInfo.y * vesselR * 0.56;
    float depthZ = inst.splineInfo.z;

    float3 angles = inst.rotInfo.xyz + float3(time * 0.52, time * 0.36, t * 4.6) * inst.rotInfo.w;
    float3x3 rotM = rotationXYZ(angles);

    // 饱满有层次的微距尺度：上段清晰饱满不发碎，下弯前景涌现晶莹大特写红细胞
    float perspectiveScale = mix(1.34, 0.72, smoothstep(0.06, 0.90, t)) * inst.splineInfo.w;
    float depthScale = mix(1.12, 0.78, depthZ * 0.5 + 0.5);
    float finalScale = 0.0415 * perspectiveScale * depthScale;

    float3 localPos = rotM * (v.posAndConcavity.xyz * finalScale);
    float3 localNorm = normalize(rotM * v.normAndPad.xyz);

    float2 worldXY = center2D + normal2D * radial + localPos.xy;

    float ndcX = worldXY.x * 2.0 - 1.0;
    float ndcY = 1.0 - (worldXY.y / H) * 2.0;
    float ndcZ = clamp(0.5 + depthZ * 0.24 + localPos.z * 1.4, 0.05, 0.95);

    float endFade = evalSubsurfaceEndFade(t);
    float growMask = (1.0 - smoothstep(emergence * 1.15 - 0.12, emergence * 1.15 + 0.02, t));
    float vis = endFade * growMask * smoothstep(0.08, 0.28, emergence);

    RBCFragIn out;
    out.position = float4(ndcX, ndcY, ndcZ, 1.0);
    out.worldNormal = localNorm;
    out.viewPos = float3(worldXY, depthZ);
    out.concavity = v.posAndConcavity.w;
    out.depthFactor = depthZ * 0.5 + 0.5;
    out.tParam = t;
    out.visibility = vis;
    return out;
}

fragment float4 rbc_fragment(
    RBCFragIn in [[stage_in]],
    constant VascularUniforms &u [[buffer(0)]]
) {
    if (in.visibility < 0.02) { discard_fragment(); }

    float3 N = normalize(in.worldNormal);
    float3 V = float3(0.0, 0.0, -1.0);
    float3 L1 = normalize(float3(-0.38, -0.66, -0.82));
    float3 L2 = normalize(float3( 0.55,  0.42, -0.60));

    float diff1 = max(dot(N, L1), 0.0);
    float diff2 = max(dot(N, L2), 0.0);
    float3 H1 = normalize(L1 + V);
    float3 H2 = normalize(L2 + V);
    float spec1 = pow(max(dot(N, H1), 0.0), 50.0);
    float spec2 = pow(max(dot(N, H2), 0.0), 22.0) * 0.28;
    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 2.5);

    // 晶莹透亮的樱桃宝石红红细胞（杜绝发黑泥暗！中心薄凹处带透射暖红次表面散射）
    float3 centerRuby = float3(0.54, 0.030, 0.028);
    float3 rimCrimson = float3(1.00, 0.135, 0.105);
    float3 baseCol    = mix(centerRuby, rimCrimson, smoothstep(0.16, 0.90, in.concavity));

    float pulseBoost = 1.0 + u.flowInfo.y * 0.18;
    float3 lit = baseCol * (0.38 + 0.78 * diff1 + 0.34 * diff2) * pulseBoost;
    // 锐利湿润的蛋白高光点 + 暖珊瑚透光边缘
    lit += float3(1.0, 0.91, 0.90) * (spec1 * 1.02 + spec2);
    lit += float3(1.0, 0.38, 0.22) * fresnel * 0.48;

    // 柔和的宝石红深层景深雾（最高仅混 38%，彻底杜绝深层细胞发黑成胡椒粉！）
    float3 rubyFog = float3(0.36, 0.022, 0.024);
    lit = mix(lit, rubyFog, in.depthFactor * 0.38);

    // 弱信号时保持色彩鲜活度不暗死（下限 0.86）
    float sqi = mix(0.86, 1.0, u.fingerInfo.w);
    return float4(lit * sqi, in.visibility * mix(0.99, 0.84, in.depthFactor));
}

// MARK: - Pass 3：高透双壁生物玻璃前壁（丝滑湿润高光丝带 + 真实壁厚折射边，对齐目标图！）

fragment float4 vascular_glass_wall_fragment(
    FullscreenOut in [[stage_in]],
    constant VascularUniforms &u [[buffer(0)]],
    constant float4 *splineData [[buffer(1)]]
) {
    float emergence = u.flowInfo.x;
    if (emergence <= 0.02) {
        return float4(0.0);
    }

    float H = u.screenInfo.z;
    float2 p = float2(in.uv.x, in.uv.y * H);

    SplineHit hit = queryMainSplineFast(p, splineData, H);
    if (!hit.insideBounds) {
        return float4(0.0);
    }

    float pulse = u.flowInfo.y;
    float roughness = u.styleInfo.y;

    float vesselR = evalVesselRadius(hit.t, u.flowInfo.z, u.styleInfo.z);
    float dVessel = hit.dist - vesselR;
    if (dVessel > 0.018) {
        return float4(0.0);
    }

    float endFade = evalSubsurfaceEndFade(hit.t);
    float growFront = emergence * 1.18;
    float vesselReveal = (1.0 - smoothstep(growFront - 0.16, growFront + 0.04, hit.t))
                       * smoothstep(0.02, 0.20, emergence)
                       * endFade;
    if (vesselReveal <= 0.01) {
        return float4(0.0);
    }

    float edgeAA = max(fwidth(dVessel), 0.0015);
    float tubeMask = (1.0 - smoothstep(-edgeAA, edgeAA, dVessel)) * vesselReveal;
    float radialNorm = clamp(hit.signedDist / max(vesselR, 0.001), -1.0, 1.0);
    float absR = abs(radialNorm);
    float zFront = sqrt(max(0.0, 1.0 - radialNorm * radialNorm));

    // 1. 晶莹双壁玻璃折射感：柔和外菲涅尔 + 真实壁厚双折射细亮边（absR ~ 0.83 与 ~ 0.96）
    float fresnel    = pow(1.0 - zFront, mix(2.35, 1.80, roughness));
    float outerRim   = exp(-pow((absR - 0.955) / 0.045, 2.0));
    float innerWall  = exp(-pow((absR - 0.825) / 0.055, 2.0)) * 0.55;

    // 2. 目标图标志性的双侧丝滑湿润高光带（主弯外侧明亮柔光带 + 对侧清透折射带）
    float specRibbon1 = exp(-pow((radialNorm + 0.68) / 0.068, 2.0)) * (0.86 - roughness * 0.22);
    float specRibbon2 = exp(-pow((radialNorm - 0.72) / 0.065, 2.0)) * (0.56 - roughness * 0.14);
    float specSheen   = exp(-pow((radialNorm + 0.44) / 0.22,  2.0)) * (0.18 - roughness * 0.05);
    float specTotal   = specRibbon1 + specRibbon2 + specSheen;

    // 3. 极细腻的内皮微纤维（随血管年龄 Tier 粗糙度渐显，年轻态极度清澈通透）
    float2 wallUV = float2(hit.t * 22.0, radialNorm * 7.5);
    float fiber = fbm2(wallUV) * 0.65 + fbm2(wallUV * 2.1 + float2(3.1, -1.7)) * 0.35;
    float frosted = mix(0.03, 0.32, roughness) * fiber * (0.35 + 0.65 * fresnel);

    // 清透玫瑰珍珠玻璃高光 + 暖红次表面透光壁（中轴保持近乎全透明，让内部红细胞晶莹凸显）
    float3 pearlGlass = mix(float3(1.00, 0.87, 0.86), float3(0.88, 0.72, 0.74), roughness);
    float3 warmSSS    = float3(1.00, 0.30, 0.22) * (0.64 + 0.36 * pulse);

    float3 wallColor = pearlGlass * (fresnel * 0.62 + specTotal * 1.05 + outerRim * 0.58 + innerWall * 0.42)
                     + warmSSS    * (fresnel * 0.44 + frosted * 0.55);

    float wallAlpha = clamp((fresnel * 0.56 + specTotal * 0.66 + outerRim * 0.40 + innerWall * 0.26 + frosted * 0.22), 0.0, 0.88) * tubeMask;

    return float4(wallColor * wallAlpha, wallAlpha);
}
