/**
 * The natural human look for the realistic man: a properly lit mouth with teeth, softer hair
 * edges, and a colourful shirt (recoloured in the shader, keeping its folds and shading).
 */
import * as THREE from "three";

export const SHIRT_COLORS: Record<string, string> = {
  burgundy: "#8e1f3d",
  royal: "#1f4fbf",
  teal: "#0f7c78",
  coral: "#e0603f",
  green: "#2f7d32",
  navy: "#1d2b53",
};

/** Individual teeth with a gum line, a biting edge, and shadow toward the mouth corners. */
function teethTexture(upper: boolean): THREE.Texture {
  const c = document.createElement("canvas");
  c.width = 512;
  c.height = 64;
  const x = c.getContext("2d")!;
  x.fillStyle = "#efe9dd";
  x.fillRect(0, 0, 512, 64);
  const widths = [52, 46, 40, 36, 32]; // incisors wide in the middle, narrower to the sides
  const seams = [256];
  let pos = 256;
  for (const w of widths) {
    pos += w;
    seams.push(pos, 512 - pos);
  }
  for (const sx of seams) {
    const g = x.createLinearGradient(sx - 5, 0, sx + 5, 0);
    g.addColorStop(0, "rgba(120,100,90,0)");
    g.addColorStop(0.5, "rgba(105,85,75,0.55)");
    g.addColorStop(1, "rgba(120,100,90,0)");
    x.fillStyle = g;
    x.fillRect(sx - 5, 0, 10, 64);
  }
  const gum = x.createLinearGradient(0, upper ? 0 : 64, 0, upper ? 16 : 48);
  gum.addColorStop(0, "rgba(170,80,85,0.95)");
  gum.addColorStop(1, "rgba(170,80,85,0)");
  x.fillStyle = gum;
  x.fillRect(0, 0, 512, 64);
  const side = x.createLinearGradient(0, 0, 512, 0);
  side.addColorStop(0, "rgba(20,8,8,0.95)");
  side.addColorStop(0.24, "rgba(20,8,8,0.12)");
  side.addColorStop(0.5, "rgba(20,8,8,0)");
  side.addColorStop(0.76, "rgba(20,8,8,0.12)");
  side.addColorStop(1, "rgba(20,8,8,0.95)");
  x.fillStyle = side;
  x.fillRect(0, 0, 512, 64);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

export interface Mouth {
  /** 0..1 jaw opening (the jawOpen face shape): the lower teeth follow it. */
  setJaw(open: number): void;
}

/** Teeth and a dark mouth cavity, attached to the head (the model's own are barely visible). */
/** Where a face shape moves the most (its strongest 4 % of vertices), in world space. */
function shapeCentre(root: THREE.Object3D, shape: string): THREE.Vector3 | null {
  let found: THREE.Vector3 | null = null;
  root.traverse((o) => {
    const mesh = o as THREE.SkinnedMesh;
    if (found || !mesh.isMesh || !mesh.morphTargetDictionary) return;
    const i = mesh.morphTargetDictionary[shape];
    const delta = i === undefined ? undefined : mesh.geometry.morphAttributes.position?.[i];
    const base = mesh.geometry.attributes.position;
    if (!delta || !base) return;
    const lens: number[] = [];
    for (let v = 0; v < delta.count; v++) lens.push(Math.hypot(delta.getX(v), delta.getY(v), delta.getZ(v)));
    const cut = [...lens].sort((a, b) => b - a)[Math.floor(lens.length * 0.04)] ?? 0;
    if (cut <= 0) return;
    const sum = new THREE.Vector3();
    let n = 0;
    for (let v = 0; v < lens.length; v++) {
      if (lens[v]! < cut) continue;
      sum.add(new THREE.Vector3(base.getX(v), base.getY(v), base.getZ(v)));
      n++;
    }
    found = mesh.localToWorld(sum.divideScalar(n));
  });
  return found;
}

export function addMouth(root: THREE.Object3D): Mouth | null {
  const head = root.getObjectByName("Head");
  const eye = root.getObjectByName("LeftEye");
  if (!head || !eye) return null;
  root.updateMatrixWorld(true);
  const e = eye.getWorldPosition(new THREE.Vector3());
  // The upper lip of this particular face, measured from its own "upper lip up" shape, so
  // the teeth sit right behind the lips on any model.
  const lip = shapeCentre(root, "mouthUpperUpLeft") ?? new THREE.Vector3(0, e.y - 0.068, e.z + 0.004);
  const R = 0.024;
  const asm = new THREE.Group();
  asm.position.set(0, lip.y - 0.006, lip.z - 0.006); // just under and behind the upper lip
  root.add(asm);
  const arc = (radius: number, h: number, mat: THREE.Material) =>
    new THREE.Mesh(new THREE.CylinderGeometry(radius, radius, h, 24, 1, true, -Math.PI * 0.42, Math.PI * 0.84), mat);
  const cavity = new THREE.Mesh(
    new THREE.SphereGeometry(1, 24, 16),
    new THREE.MeshStandardMaterial({ color: 0x1c0a0c, roughness: 1 }),
  );
  cavity.scale.set(R, R * 0.8, R);
  cavity.position.set(0, -0.004, -R * 1.45);
  asm.add(cavity);
  const upper = arc(R, 0.0108, new THREE.MeshStandardMaterial({ map: teethTexture(true), roughness: 0.32, side: THREE.DoubleSide }));
  upper.position.set(0, 0.0005, -R + 0.004);
  asm.add(upper);
  const jaw = new THREE.Group();
  jaw.position.set(0, 0, -0.075); // hinge near the ear
  asm.add(jaw);
  const lower = arc(R * 0.93, 0.0085, new THREE.MeshStandardMaterial({ map: teethTexture(false), roughness: 0.32, side: THREE.DoubleSide }));
  lower.position.set(0, -0.0042, 0.075 - R * 0.93 + 0.003);
  jaw.add(lower);
  for (const m of [cavity, upper, lower]) m.frustumCulled = false;
  head.attach(asm); // from now on it moves with the head
  return { setJaw: (open) => (jaw.rotation.x = open * 0.33) };
}

/** Softer hair edges and a colourful shirt. */
export function applyHumanLook(root: THREE.Object3D, shirt: string | null) {
  const color = { value: new THREE.Color(shirt ?? "#ffffff") };
  root.traverse((o) => {
    const mesh = o as THREE.Mesh;
    if (!mesh.isMesh) return;
    for (const m of ([] as THREE.Material[]).concat(mesh.material)) {
      const mat = m as THREE.MeshStandardMaterial;
      if (mat.name === "hair") {
        mat.alphaToCoverage = true; // smooth strand edges with multisampling
        mat.alphaTest = 0.5;
        mat.roughness = 1; // hair is matte: no plastic shine from the studio light
        mat.envMapIntensity = 0.35;
        mat.color.setScalar(0.85);
      } else if (mat.name === "head") {
        mat.roughness = 0.68; // skin and the hair painted on the scalp: soft, not glossy
        mat.envMapIntensity = 0.7;
      } else if (mat.name === "body" && shirt) {
        mat.onBeforeCompile = (shader) => {
          shader.uniforms.uShirt = color;
          shader.fragmentShader = shader.fragmentShader
            .replace("#include <common>", "#include <common>\nuniform vec3 uShirt;")
            .replace(
              "#include <map_fragment>",
              `#include <map_fragment>
{
  // The shirt is the light, bluish part of the texture (skin is warmer, jeans darker,
  // the undershirt neutral white). Recolour it, keeping its folds and shading.
  vec3 c = diffuseColor.rgb;
  float lum = dot(c, vec3(0.2126, 0.7152, 0.0722));
  float shirt = smoothstep(0.008, 0.045, c.b - c.r) * smoothstep(0.07, 0.16, lum);
  diffuseColor.rgb = mix(c, uShirt * clamp(lum / 0.5, 0.0, 1.6), shirt);
}`,
            );
        };
        mat.customProgramCacheKey = () => "aee-shirt";
        mat.needsUpdate = true;
      }
    }
  });
  return { setShirt: (hex: string) => color.value.set(hex) };
}

/**
 * Soft contact shadows baked in TextureCraft (ambient occlusion): eye sockets, nostrils, the
 * lip line, ears and clothing folds. Without them a real-time face looks flat and evenly lit.
 */
export function applyBakedShadows(root: THREE.Object3D, maps: Record<string, string>, strength: Record<string, number>) {
  const loader = new THREE.TextureLoader();
  root.traverse((o) => {
    const mesh = o as THREE.Mesh;
    if (!mesh.isMesh) return;
    for (const m of ([] as THREE.Material[]).concat(mesh.material)) {
      const mat = m as THREE.MeshStandardMaterial;
      const url = maps[mat.name];
      if (!url) continue;
      loader.load(url, (tex) => {
        tex.flipY = false; // glTF texture orientation, like the model's own maps
        tex.colorSpace = THREE.NoColorSpace;
        mat.aoMap = tex;
        mat.aoMapIntensity = strength[mat.name] ?? 0.6;
        mat.needsUpdate = true;
      });
    }
  });
}

/** Cuts parts out of a material with a mask (black = hidden), e.g. a hat over real hair. */
export function hideParts(root: THREE.Object3D, material: string, maskUrl: string) {
  new THREE.TextureLoader().load(maskUrl, (tex) => {
    tex.flipY = false;
    tex.colorSpace = THREE.NoColorSpace;
    root.traverse((o) => {
      const mesh = o as THREE.Mesh;
      if (!mesh.isMesh) return;
      for (const m of ([] as THREE.Material[]).concat(mesh.material)) {
        const mat = m as THREE.MeshStandardMaterial;
        if (mat.name !== material) continue;
        mat.alphaMap = tex;
        mat.alphaTest = 0.5;
        mat.needsUpdate = true;
      }
    });
  });
}

/**
 * Kurta colours. Colour psychology for a warm, attractive, trustworthy companion: red tones
 * make men look more attractive and confident (Elliot et al., "romantic red"), blue reads as
 * trustworthy and calm, saffron and gold feel festive and warm in Indian culture.
 */
const KURTA_HEM_Z = 62; // knee-length kurta; the pajama below stays cream
const COLLAR_Z = 156;
const PLACKET_LOW_Z = 118;

export const KURTA_COLORS: Record<string, string> = {
  maroon: "#560c20", peacock: "#0b5f73", saffron: "#d9822b", emerald: "#11694a", royal: "#233f94", white: "#f2efe8",
};

/** Dyes the white kurta (not the pajama, skin or sandals) and adds gold thread at the collar
 * and button placket. Masks use the model's bind pose: centimetres, z up, facing -y. */
export function applyKurta(root: THREE.Object3D, color: string, opts: { hemZ?: number; trim?: boolean } = {}) {
  const hemZ = opts.hemZ ?? KURTA_HEM_Z;
  const trim = opts.trim ?? true;
  const uKurta = { value: new THREE.Color(color) };
  root.traverse((o) => {
    const mesh = o as THREE.Mesh;
    if (!mesh.isMesh) return;
    for (const m of ([] as THREE.Material[]).concat(mesh.material)) {
      const mat = m as THREE.MeshStandardMaterial;
      if (mat.name !== "body") continue;
      mat.onBeforeCompile = (shader) => {
        shader.uniforms.uKurta = uKurta;
        shader.vertexShader = shader.vertexShader
          .replace("#include <common>", "#include <common>\nvarying vec3 vObj;")
          .replace("#include <begin_vertex>", "#include <begin_vertex>\nvObj = position;");
        shader.fragmentShader = shader.fragmentShader
          .replace("#include <common>", "#include <common>\nuniform vec3 uKurta;\nvarying vec3 vObj;")
          .replace(
            "#include <map_fragment>",
            `#include <map_fragment>
{
  vec3 c = diffuseColor.rgb;
  float lum = dot(c, vec3(0.2126, 0.7152, 0.0722));
  float mx = max(c.r, max(c.g, c.b));
  float sat = (mx - min(c.r, min(c.g, c.b))) / max(mx, 1e-3);
  // Cloth is everything that is not skin (warm and saturated) and not the dark sandals.
  float skin = smoothstep(0.2, 0.3, sat) * step(c.b + 0.03, c.r);
  float cloth = (1.0 - skin) * smoothstep(0.1, 0.18, lum);
  float kurta = cloth * smoothstep(${hemZ - 2}.0, ${hemZ + 2}.0, vObj.z);
  vec3 shade = vec3(clamp(lum / 0.85, 0.0, 1.1));
  vec3 dyed = uKurta * shade;
  // gold thread: the collar band and the placket down the front
  float collar = smoothstep(${COLLAR_Z}.0, ${COLLAR_Z + 1}.0, vObj.z);
  float placket = (1.0 - smoothstep(1.4, 2.2, abs(vObj.x))) * step(vObj.y, 0.0)
                * smoothstep(${PLACKET_LOW_Z}.0, ${PLACKET_LOW_Z + 2}.0, vObj.z);
  float gold = ${trim ? "1.0" : "0.0"} * kurta * max(collar, placket);
  dyed = mix(dyed, vec3(0.64, 0.40, 0.07) * min(shade * 1.15, vec3(1.0)), gold);
  diffuseColor.rgb = mix(c, dyed, kurta);
}`,
          );
      };
      mat.customProgramCacheKey = () => `aee-kurta-${hemZ}-${trim}`;
      mat.needsUpdate = true;
    }
  });
}
