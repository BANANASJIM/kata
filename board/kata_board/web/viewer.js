// The one 3D view: shows a version, keeps the camera, and colours what a person asked to see.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

const KEPT = 6;
const FLASH_MS = 1600;
const BLUE = new THREE.Color("#2f6fd0");
const CLAY = { bone: "#e6dfca", muscle: "#b9675c", skin: "#e8c7b2", body: "#e8c7b2", hair: "#8d8396" };
// A see-through surface stays readable at its outline, where it turns away from the eye.
const RIM = `
  float turned = 1.0 - abs(dot(normal, normalize(vViewPosition)));
  diffuseColor.a *= ghost + (1.0 - ghost) * 0.7 * pow(turned, 2.5);
#include <opaque_fragment>`;

// From the inside out. Names Kata does not use are taken for something worn.
const DEPTH = { bone: 0, muscle: 1, body: 2, skin: 2, head: 2, eye: 2, brow: 2, mouth: 2, ear: 2 };
const WORN = 3;
const depthOf = (layer) => DEPTH[layer] ?? WORN;

export const layerOf = (path) => path.split(/[._]/)[0];

export function createViewer(canvas) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.localClippingEnabled = true;
  const scene = new THREE.Scene();
  scene.add(new THREE.HemisphereLight("#ffffff", "#9aa8a0", 2));
  const key = new THREE.DirectionalLight("#ffffff", 1.8);
  const camera = new THREE.PerspectiveCamera(28, 1, 0.01, 100);
  camera.add(key);
  key.position.set(0.6, 0.9, 1);
  scene.add(camera);
  const controls = new OrbitControls(camera, canvas);
  const loader = new GLTFLoader();
  const plane = new THREE.Plane(new THREE.Vector3(0, 0, -1), 0);
  const cache = new Map();
  const layers = new Map();
  let ghost = 0.2;
  // Drawn just before a see-through layer, so only its nearest surface shows and its parts do not pile up.
  const mask = new THREE.MeshBasicMaterial({
    colorWrite: false,
    transparent: true,
    side: THREE.DoubleSide,
    polygonOffset: true,
    polygonOffsetFactor: 1,
    polygonOffsetUnits: 1,
  });
  let current = null;
  let wanted = null;
  let framedFor = null;
  let section = null;
  let cut = null;
  let queued = false;

  const draw = () => {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => {
      queued = false;
      renderer.render(scene, camera);
    });
  };
  controls.addEventListener("change", draw);
  new ResizeObserver(() => {
    const { clientWidth: width, clientHeight: height } = canvas.parentElement;
    renderer.setSize(width, height, false);
    camera.aspect = width / Math.max(height, 1);
    camera.updateProjectionMatrix();
    draw();
  }).observe(canvas.parentElement);

  function prepare(root) {
    const parts = [];
    root.traverse((object) => {
      if (!object.isMesh) return;
      let node = object;
      while (node && !node.userData.kata) node = node.parent;
      const path = node?.userData.kata.path ?? object.name;
      const bare = object.material.name === "";
      object.material = object.material.clone();
      object.material.side = THREE.DoubleSide;
      object.material.clippingPlanes = [];
      object.frustumCulled = false;
      if (bare) {
        object.material.color.set(CLAY[layerOf(path)] ?? "#cfd4cf");
        object.material.roughness = 0.85;
        object.material.metalness = 0;
        if (!object.geometry.attributes.normal) object.geometry.computeVertexNormals();
      }
      const part = {
        path,
        layer: layerOf(path),
        object,
        transparent: object.material.transparent,
        glow: object.material.emissive?.clone(),
        ghost: { value: 1 },
        mask: null,
      };
      if (object.material.isMeshStandardMaterial) {
        object.material.onBeforeCompile = (shader) => {
          shader.uniforms.ghost = part.ghost;
          shader.fragmentShader = `uniform float ghost;\n${shader.fragmentShader.replace("#include <opaque_fragment>", RIM)}`;
        };
      }
      parts.push(part);
    });
    return { root, parts, order: inward(root, parts), box: new THREE.Box3().setFromObject(root) };
  }

  // Layer names from the innermost to the outermost; alike ones by the room each one takes.
  function inward(root, parts) {
    root.updateMatrixWorld(true);
    const boxes = new Map();
    for (const { layer, object } of parts) {
      if (!boxes.has(layer)) boxes.set(layer, new THREE.Box3());
      boxes.get(layer).expandByObject(object);
    }
    const room = (layer) => {
      const { x, y, z } = boxes.get(layer).getSize(new THREE.Vector3());
      return x * y * z;
    };
    return [...boxes.keys()].sort((a, b) => depthOf(a) - depthOf(b) || room(a) - room(b));
  }

  function release({ parts }) {
    for (const { object } of parts) {
      object.geometry.dispose();
      object.skeleton?.dispose();
      for (const value of Object.values(object.material)) if (value?.isTexture) value.dispose();
      object.material.dispose();
    }
  }

  async function open(url) {
    if (!cache.has(url)) {
      const loading = loader.loadAsync(url).then((file) => prepare(file.scene));
      loading.catch(() => cache.delete(url));
      cache.set(url, loading);
    }
    const loading = cache.get(url);
    cache.delete(url);
    cache.set(url, loading);
    const model = await loading;
    for (const [old, other] of cache) {
      if (cache.size <= KEPT) break;
      if (old === url) continue;
      cache.delete(old);
      other.then((unused) => {
        if (unused !== current) release(unused);
      });
    }
    return model;
  }

  function frame(box) {
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    const reach = Math.max(size.y, size.x / Math.max(camera.aspect, 0.1), 0.05);
    const distance = (reach / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)))) * 1.12 + size.z / 2;
    camera.position.copy(center).add(new THREE.Vector3(0.28, 0.06, 1).normalize().multiplyScalar(distance));
    camera.near = distance / 200;
    camera.far = distance * 20;
    camera.updateProjectionMatrix();
    controls.target.copy(center);
    controls.update();
  }

  // The same surface in the same pose, for the mask.
  function cover(object) {
    const twin = object.isSkinnedMesh
      ? new THREE.SkinnedMesh(object.geometry, mask)
      : new THREE.Mesh(object.geometry, mask);
    if (object.isSkinnedMesh) twin.bind(object.skeleton, object.bindMatrix);
    twin.morphTargetInfluences = object.morphTargetInfluences;
    twin.frustumCulled = false;
    object.add(twin);
    return twin;
  }

  function dress() {
    if (!current) return;
    const planes = cut === null ? [] : [plane];
    mask.clippingPlanes = planes;
    for (const part of current.parts) {
      const { layer, object, transparent } = part;
      const look = layers.get(layer) ?? "shown";
      const faint = look === "faint";
      const order = current.order.indexOf(layer) * 2;
      object.visible = look !== "hidden";
      object.renderOrder = order + 1;
      part.ghost.value = faint ? ghost : 1;
      // Glass and hair cards are see-through in places already, so they must not mask what is behind them.
      if (faint && !part.mask && !transparent && !object.material.alphaTest) part.mask = cover(object);
      if (part.mask) {
        part.mask.visible = faint;
        part.mask.renderOrder = order;
      }
      object.material.transparent = transparent || faint;
      object.material.depthWrite = !faint;
      object.material.clippingPlanes = planes;
      object.material.needsUpdate = true;
    }
    if (cut !== null && section) {
      const { min, max } = section;
      plane.constant = min.z + (max.z - min.z) * cut;
    }
    draw();
  }

  function flash(paths) {
    const changed = new Set(paths);
    const lit = current.parts.filter(({ path, object }) => changed.has(path) && object.material.emissive);
    const started = performance.now();
    const step = (now) => {
      const left = Math.max(0, 1 - (now - started) / FLASH_MS);
      for (const { object, glow } of lit)
        object.material.emissive
          .copy(BLUE)
          .multiplyScalar(left * 0.9)
          .add(glow);
      draw();
      if (left > 0) requestAnimationFrame(step);
    };
    if (lit.length) requestAnimationFrame(step);
  }

  return {
    // Resolves to the model's layers, or null when a later request replaced this one.
    async show(url, { subject, changed = [] } = {}) {
      wanted = url;
      const model = await open(url);
      if (wanted !== url) return null;
      if (current !== model) {
        const last = current;
        current = model;
        scene.add(model.root);
        if (last) {
          scene.remove(last.root);
          Promise.all([...cache.values()].map((loading) => loading.catch(() => null))).then((kept) => {
            if (last !== current && !kept.includes(last)) release(last);
          });
        }
      }
      if (framedFor !== subject && !model.box.isEmpty()) {
        framedFor = subject;
        // The cut stays where it is while the model changes, so two versions show the same section.
        section = model.box;
        frame(model.box);
      }
      dress();
      flash(changed);
      return model.order;
    },
    clear() {
      wanted = null;
      if (current) scene.remove(current.root);
      current = null;
      draw();
    },
    subject: () => (current ? framedFor : null),
    setLayer(layer, look) {
      layers.set(layer, look);
      dress();
    },
    // Makes whatever covers the rest see-through: what is worn, or else the skin.
    seeThrough(on) {
      if (!current) return;
      const look = (layer) => layers.get(layer) ?? "shown";
      const shown = current.order.filter((layer) => look(layer) === "shown");
      const outer = shown.length && depthOf(shown.at(-1));
      for (const layer of current.order) {
        if (on && look(layer) === "shown" && depthOf(layer) === outer) layers.set(layer, "faint");
        if (!on && look(layer) === "faint") layers.set(layer, "shown");
      }
      dress();
    },
    layer: (layer) => layers.get(layer) ?? "shown",
    // How much of a see-through layer is left, from 0 to 1.
    setGhost(value) {
      ghost = value;
      dress();
    },
    setCut(value) {
      cut = value;
      dress();
    },
    reframe() {
      if (!current || current.box.isEmpty()) return;
      section = current.box;
      frame(section);
      dress();
    },
  };
}
