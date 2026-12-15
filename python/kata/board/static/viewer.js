import * as THREE from "three";
import { GLTFLoader } from "./vendor/GLTFLoader.js";
import { OrbitControls } from "./vendor/OrbitControls.js";

// Defaults per name prefix; "skin" turns translucent only when other groups exist.
const GROUP_STYLE = {
  skin: { color: 0xf0c8b0, opacity: 0.35 },
  bone: { color: 0xf2ecd4 },
  muscle: { color: 0xb02020 },
};
const AXES = ["X", "Y", "Z"];

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(devicePixelRatio);
renderer.localClippingEnabled = true;
document.body.append(renderer.domElement);

const scene = new THREE.Scene();
scene.add(new THREE.HemisphereLight(0xffffff, 0x444455, 2.5));
const sun = new THREE.DirectionalLight(0xffffff, 2);
sun.position.set(1, 2, 3);
scene.add(sun);

const camera = new THREE.PerspectiveCamera(35, 1, 0.01, 1000);
const controls = new OrbitControls(camera, renderer.domElement);

function resize() {
  renderer.setSize(innerWidth, innerHeight);
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
}
addEventListener("resize", resize);
resize();

const gltf = await new GLTFLoader().loadAsync(new URLSearchParams(location.search).get("src"));
scene.add(gltf.scene);

const box = new THREE.Box3().setFromObject(gltf.scene);
const center = box.getCenter(new THREE.Vector3());
const size = box.getSize(new THREE.Vector3()).length();
controls.target.copy(center);
camera.position.copy(center).add(new THREE.Vector3(0, 0, size * 1.6));
controls.update();

const $ = (id) => document.getElementById(id);

document.getElementById("wire").onclick = () => {
  gltf.scene.traverse((o) => {
    for (const m of [o.material].flat()) if (m) m.wireframe = !m.wireframe;
  });
};

// Layers: meshes grouped by the name prefix before the first separator.
const groups = new Map();
gltf.scene.traverse((o) => {
  if (!o.isMesh) return;
  o.material = o.material.clone();
  const name = o.name || o.parent?.name || "mesh";
  const [prefix, rest] = name.split(/_(.*)/s);
  const key = rest === undefined ? "other" : prefix.toLowerCase();
  if (!groups.has(key)) groups.set(key, []);
  groups.get(key).push({ mesh: o, name });
});

const layered = groups.size > 1;
const clip = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
const layersEl = $("layers");

function add(parent, tag, props = {}) {
  const el = Object.assign(document.createElement(tag), props);
  parent.append(el);
  return el;
}

function checkbox(parent, text, checked, onchange) {
  const label = add(parent, "label");
  const input = add(label, "input", { type: "checkbox", checked });
  label.append(text);
  input.onchange = () => onchange(input.checked);
  return { label, input };
}

for (const [key, members] of groups) {
  const style = GROUP_STYLE[key] ?? {};
  const group = add(layersEl, "details", { className: "group", open: true });
  const head = add(group, "summary");
  const memberBoxes = [];
  checkbox(head, `${key} (${members.length})`, true, (on) => {
    for (const { mesh, input } of memberBoxes) {
      mesh.visible = on;
      input.checked = on;
    }
  });
  const opacity = style.opacity !== undefined && layered ? style.opacity : 1;
  const slider = add(add(group, "label", { className: "opacity", textContent: "opacity " }), "input", {
    type: "range", min: 0, max: 1, step: 0.01, value: opacity,
  });
  const apply = () => {
    for (const { mesh } of members) {
      const m = mesh.material;
      m.opacity = Number(slider.value);
      m.transparent = m.opacity < 1;
      m.depthWrite = !m.transparent;
      mesh.renderOrder = m.transparent ? 1 : 0;
    }
  };
  slider.oninput = apply;
  for (const { mesh, name } of members) {
    const m = mesh.material;
    if (!m.map && style.color !== undefined) m.color.setHex(style.color);
    m.clippingPlanes = [];
    m.side = THREE.DoubleSide;
    const { label, input } = checkbox(group, name, true, (on) => (mesh.visible = on));
    label.className = "member";
    memberBoxes.push({ mesh, input });
  }
  apply();
}

// Section plane: keeps the side the normal points to; the cut shows the interior via double-sided faces.
const planeAxis = () => AXES.indexOf($("axis").value);
function updatePlane() {
  const a = planeAxis();
  const sign = $("flip").checked ? -1 : 1;
  const pos = box.min.getComponent(a) + Number($("pos").value) * (box.max.getComponent(a) - box.min.getComponent(a));
  clip.normal.set(0, 0, 0).setComponent(a, sign);
  clip.constant = -sign * pos;
  const planes = $("cut").checked ? [clip] : [];
  for (const members of groups.values()) for (const { mesh } of members) mesh.material.clippingPlanes = planes;
}
for (const id of ["cut", "axis", "flip", "pos"]) $(id).oninput = updatePlane;
updatePlane();

renderer.setAnimationLoop(() => renderer.render(scene, camera));
