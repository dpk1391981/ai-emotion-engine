/**
 * "Robot human" look for the realistic man: the face stays human (it carries every
 * expression), everything else becomes an android.
 *
 *   face      human skin, slightly smoother and paler (synthetic), framed by a glowing seam
 *   skull     white ceramic shell with a centre panel line; glowing rings where the ears were
 *   body      white ceramic shell with panel seams that glow in the AI's emotion colour,
 *             a light in the chest, graphite hands and lower body
 *   hair      removed
 *
 * Done in the shaders (no extra meshes): the masks use the model's own bind-pose coordinates,
 * which for this avatar are centimetres, z up, facing -y.
 */
import * as THREE from "three";

const SHARED = /* glsl */ `
uniform vec3 uGlow;
uniform float uGlowK;
uniform float uPart; // 0 head, 1 body
uniform float uEyeZ;
varying vec3 vObj;
`;

const MASKS = /* glsl */ `
float rob = 1.0;
float seam = 0.0;
float groove = 0.0;
float graph = 0.0;
float core = 0.0;
{
  vec3 P = vObj;
  if (uPart < 0.5) {
    // The human face: in front, below the hairline, above the jaw, between the cheeks.
    float f = smoothstep(-1.5, -3.6, P.y)
            * (1.0 - smoothstep(uEyeZ + 4.8, uEyeZ + 6.4, P.z))
            * smoothstep(149.5, 151.8, P.z)
            * (1.0 - smoothstep(6.6, 7.8, abs(P.x)));
    rob = 1.0 - f;
    seam = min(1.0, 6.0 * f * (1.0 - f));
    graph = 1.0 - smoothstep(148.0, 150.5, P.z); // the neck: dark, mechanical
    // centre panel line over the skull, and a ring of light at each ear
    seam = max(seam, (1.0 - smoothstep(0.05, 0.25, abs(P.x))) * step(uEyeZ + 7.0, P.z) * 0.7);
    float dEar = length(vec2(P.y - 1.0, P.z - (uEyeZ - 3.5)));
    seam = max(seam, (1.0 - smoothstep(0.25, 0.7, abs(dEar - 2.3))) * smoothstep(7.0, 7.8, abs(P.x)));
    vec3 skin = mix(diffuseColor.rgb, vec3(dot(diffuseColor.rgb, vec3(0.299, 0.587, 0.114))), 0.2) * 1.05;
    vec3 shell = mix(vec3(0.74, 0.77, 0.82), vec3(0.12, 0.13, 0.16), graph);
    // neck rings
    groove = graph * smoothstep(0.42, 0.48, abs(fract(P.z / 1.6) - 0.5));
    diffuseColor.rgb = mix(skin, shell * (1.0 - 0.5 * groove), rob);
  } else {
    // graphite: lower body, forearms and hands, and a strip down each side of the trunk
    graph = max(1.0 - smoothstep(90.0, 93.0, P.z), smoothstep(36.0, 39.0, abs(P.x)));
    graph = max(graph, smoothstep(12.5, 14.0, abs(P.x)) * (1.0 - smoothstep(17.0, 18.5, abs(P.x))) * step(P.z, 138.0));
    // panel seams: rings around the arms, bands around the trunk
    float band = abs(P.x) > 24.0 ? abs(P.x) / 8.5 : P.z / 10.5;
    float d = abs(fract(band) - 0.5);
    groove = smoothstep(0.44, 0.49, d);
    seam = groove;
    // the chest light
    float r = length(vec2(P.x, P.z - 134.0));
    core = (1.0 - smoothstep(2.2, 2.9, r)) * step(P.y, -3.0);
    seam = max(seam, (1.0 - smoothstep(0.2, 0.6, abs(r - 4.0))) * step(P.y, -3.0));
    diffuseColor.rgb = mix(vec3(0.74, 0.77, 0.82), vec3(0.12, 0.13, 0.16), graph) * (1.0 - 0.6 * groove);
  }
}
`;

function robotize(mat: THREE.MeshStandardMaterial, part: 0 | 1, eyeZ: number, glow: { value: THREE.Color }, k: { value: number }) {
  if (part === 1 && mat.normalScale) mat.normalScale.setScalar(0.25); // fabric folds -> smooth shell
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uGlow = glow;
    shader.uniforms.uGlowK = k;
    shader.uniforms.uPart = { value: part };
    shader.uniforms.uEyeZ = { value: eyeZ };
    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", "#include <common>\nvarying vec3 vObj;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\nvObj = position;");
    shader.fragmentShader = shader.fragmentShader
      .replace("#include <common>", `#include <common>\n${SHARED}`)
      .replace("#include <map_fragment>", `#include <map_fragment>\n${MASKS}`)
      .replace("#include <roughnessmap_fragment>", "#include <roughnessmap_fragment>\nroughnessFactor = mix(roughnessFactor, mix(0.28, 0.45, graph), rob);")
      .replace("#include <metalnessmap_fragment>", "#include <metalnessmap_fragment>\nmetalnessFactor = mix(metalnessFactor, mix(0.15, 0.65, graph), rob);")
      .replace("#include <emissivemap_fragment>", "#include <emissivemap_fragment>\ntotalEmissiveRadiance += uGlow * uGlowK * (seam + core * 2.5);");
  };
  mat.customProgramCacheKey = () => `aee-android-${part}`;
  mat.needsUpdate = true;
}

export interface AndroidLook {
  setColor(hex: string): void;
  tick(t: number, speaking: number): void;
}

export function applyAndroidLook(root: THREE.Object3D): AndroidLook {
  const glow = { value: new THREE.Color("#64748b") };
  const k = { value: 1.8 };
  // Eye height in the model's own coordinates sets where the face ends.
  let eyeZ = 168.6;
  let skinned: THREE.SkinnedMesh | null = null;
  root.traverse((o) => {
    if ((o as THREE.SkinnedMesh).isSkinnedMesh && !skinned) skinned = o as THREE.SkinnedMesh;
  });
  const eye = root.getObjectByName("LeftEye");
  if (skinned && eye) {
    root.updateMatrixWorld(true);
    eyeZ = (skinned as THREE.SkinnedMesh).worldToLocal(eye.getWorldPosition(new THREE.Vector3())).z;
  }
  root.traverse((o) => {
    const mesh = o as THREE.Mesh;
    if (!mesh.isMesh) return;
    for (const m of ([] as THREE.Material[]).concat(mesh.material)) {
      const mat = m as THREE.MeshStandardMaterial;
      if (mat.name === "hair") mat.visible = false;
      else if (mat.name === "head") robotize(mat, 0, eyeZ, glow, k);
      else if (mat.name === "body") robotize(mat, 1, eyeZ, glow, k);
    }
  });
  return {
    setColor: (hex) => glow.value.set(hex),
    // Lights breathe slowly, and brighten with the voice.
    tick: (t, speaking) => (k.value = 1.7 + 0.35 * Math.sin(t * 2.2) + 1.2 * speaking),
  };
}
