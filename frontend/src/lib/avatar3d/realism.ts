/**
 * Photographic detail for the realistic human (Rocketbox model), as a graphics pass on top of
 * its own textures. Each material covers several surfaces in one texture atlas (the head: skin,
 * eyeballs, mouth, hair; the body: shirt, hands, trousers), so every change is masked per pixel:
 *
 *   skin    soft light that bleeds warm-red into the shadow edge (an approximation of light
 *           scattering under the skin), a faint velvet sheen and a slight oily gloss
 *   eyes    a wet cornea: glossy, with sharp catchlights from the studio lights (the eyeball
 *           island of the head texture, UV x 0.20-0.355, y 0-0.155: found by looking at it)
 *   mouth   moist (lower roughness) inside the lips
 *   cloth   matte cotton with a soft fabric sheen (it rendered like satin before)
 *
 * Call toPhysical() before other material patches (recolouring, baked shadows), and
 * addDetail() after them: it chains onto their shader changes.
 */
import * as THREE from "three";

/** Swaps MeshStandardMaterial for MeshPhysicalMaterial (sheen, clearcoat), keeping its maps. */
export function toPhysical(root: THREE.Object3D) {
  root.traverse((o) => {
    const mesh = o as THREE.Mesh;
    if (!mesh.isMesh) return;
    const swap = (m: THREE.Material) => {
      const s = m as THREE.MeshStandardMaterial;
      if (!(s as { isMeshStandardMaterial?: boolean }).isMeshStandardMaterial || (s as { isMeshPhysicalMaterial?: boolean }).isMeshPhysicalMaterial) return m;
      if (s.name !== "head" && s.name !== "body") return m;
      const p = new THREE.MeshPhysicalMaterial({
        name: s.name, color: s.color, map: s.map, normalMap: s.normalMap, normalScale: s.normalScale,
        roughness: s.roughness, metalness: s.metalness, roughnessMap: s.roughnessMap, metalnessMap: s.metalnessMap,
        aoMap: s.aoMap, aoMapIntensity: s.aoMapIntensity, emissive: s.emissive, emissiveMap: s.emissiveMap,
        transparent: s.transparent, opacity: s.opacity, alphaTest: s.alphaTest, side: s.side,
        envMapIntensity: s.envMapIntensity,
      });
      s.dispose();
      return p;
    };
    mesh.material = Array.isArray(mesh.material) ? mesh.material.map(swap) : swap(mesh.material);
  });
}

const MASKS = /* glsl */ `
float aeeSkin = 0.0;
float aeeEye = 0.0;
float aeeMouth = 0.0;
float aeeCloth = 0.0;
`;

/** Per-pixel surface masks from the model's own texture (linear colour) and its UV layout. */
function maskCode(head: boolean) {
  return /* glsl */ `
{
  vec3 c0 = texture2D( map, vMapUv ).rgb;
  float lum0 = dot( c0, vec3( 0.2126, 0.7152, 0.0722 ) );
  float mx0 = max( c0.r, max( c0.g, c0.b ) );
  float sat0 = ( mx0 - min( c0.r, min( c0.g, c0.b ) ) ) / max( mx0, 1e-3 );
  float warm = smoothstep( 0.16, 0.28, sat0 ) * step( c0.b + 0.02, c0.r );
  ${head ? `
  vec2 uv0 = vMapUv;
  aeeEye = 1.0 - smoothstep( 0.0, 0.012, max( max( 0.2 - uv0.x, uv0.x - 0.355 ), uv0.y - 0.155 ) );
  aeeMouth = ( 1.0 - aeeEye ) * step( uv0.x, 0.2 ) * step( uv0.y, 0.36 );
  aeeSkin = warm * smoothstep( 0.04, 0.09, lum0 ) * ( 1.0 - aeeEye ) * ( 1.0 - aeeMouth );` : `
  aeeSkin = warm * smoothstep( 0.05, 0.1, lum0 );
  aeeCloth = ( 1.0 - aeeSkin ) * smoothstep( 0.012, 0.03, lum0 );`}
}`;
}

/** Light bleeding into the shadow side of skin (wrap lighting with a red shift). */
const SKIN_SCATTER = /* glsl */ `vec3 irradiance = dotNL * directLight.color;
	float aeeWrap = saturate( ( dot( geometryNormal, directLight.direction ) + 0.45 ) / 1.45 );
	reflectedLight.directDiffuse += max( aeeWrap - dotNL, 0.0 ) * directLight.color
		* vec3( 0.9, 0.42, 0.3 ) * aeeSkin * BRDF_Lambert( material.diffuseColor ) * 0.6;`;

/** Adds the skin, eye, mouth and cloth detail (after any other patches on these materials). */
export function addDetail(root: THREE.Object3D) {
  root.traverse((o) => {
    const mesh = o as THREE.Mesh;
    if (!mesh.isMesh) return;
    for (const m of ([] as THREE.Material[]).concat(mesh.material)) {
      const mat = m as THREE.MeshPhysicalMaterial;
      if (!mat.isMeshPhysicalMaterial || (mat.name !== "head" && mat.name !== "body")) continue;
      const head = mat.name === "head";
      if (head) {
        mat.roughness = 0.52;
        mat.sheen = 0.35; // the soft, slightly velvety rim of real skin
        mat.sheenRoughness = 0.55;
        mat.sheenColor = new THREE.Color(1.0, 0.74, 0.64);
        mat.clearcoat = 0.06; // a faint natural gloss; the eyes get a full, sharp cornea
        mat.clearcoatRoughness = 0.42;
        mat.envMapIntensity = 0.85;
      } else {
        mat.sheen = 0.7; // cotton: matte, with a soft dusty sheen at grazing angles
        mat.sheenRoughness = 0.75;
        mat.sheenColor = new THREE.Color(0.62, 0.55, 0.55);
        mat.envMapIntensity = 0.6;
      }
      const before = mat.onBeforeCompile.bind(mat);
      const key = mat.customProgramCacheKey.bind(mat);
      mat.onBeforeCompile = (shader, renderer) => {
        before(shader, renderer);
        shader.fragmentShader = shader.fragmentShader
          .replace("#include <common>", `#include <common>\n${MASKS}`)
          .replace("#include <map_fragment>", `#include <map_fragment>\n${maskCode(head)}`)
          .replace(
            "#include <roughnessmap_fragment>",
            `#include <roughnessmap_fragment>
roughnessFactor = mix( roughnessFactor, 0.5, aeeSkin );
roughnessFactor = mix( roughnessFactor, 0.12, aeeEye );
roughnessFactor = mix( roughnessFactor, 0.32, aeeMouth );
roughnessFactor = mix( roughnessFactor, 0.93, aeeCloth );`,
          )
          .replace(
            "#include <lights_physical_fragment>",
            `#include <lights_physical_fragment>
#ifdef USE_CLEARCOAT
material.clearcoat = max( material.clearcoat * aeeSkin, aeeEye );
material.clearcoatRoughness = mix( material.clearcoatRoughness, 0.035, aeeEye );
#endif
#ifdef USE_SHEEN
material.sheenColor *= aeeSkin + aeeCloth;
${head ? "" : "material.sheenColor = mix( material.sheenColor, material.diffuseColor * 1.8 + 0.06, aeeCloth * 0.6 );"}
#endif`,
          )
          .replace(
            "#include <lights_physical_pars_fragment>",
            THREE.ShaderChunk.lights_physical_pars_fragment.replace("vec3 irradiance = dotNL * directLight.color;", SKIN_SCATTER),
          );
      };
      mat.customProgramCacheKey = () => `${key()}|aee-detail-${head ? "h" : "b"}`;
      mat.needsUpdate = true;
    }
  });
}

/** Soft shadows from the key light (hands on the chest, the chin on the neck). */
export function enableShadows(renderer: THREE.WebGLRenderer, key: THREE.DirectionalLight, root: THREE.Object3D, scene: THREE.Scene) {
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  key.castShadow = true;
  key.shadow.mapSize.set(1024, 1024);
  key.shadow.bias = -0.0004;
  key.shadow.normalBias = 0.02;
  const cam = key.shadow.camera as THREE.OrthographicCamera;
  cam.left = -0.55; cam.right = 0.55; cam.top = 0.55; cam.bottom = -0.55; cam.near = 0.5; cam.far = 7;
  key.target.position.set(0, 1.4, 0); // the chest: the shadow map covers the upper body tightly
  scene.add(key.target);
  root.traverse((o) => {
    const mesh = o as THREE.Mesh;
    if (!mesh.isMesh) return;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
  });
}
