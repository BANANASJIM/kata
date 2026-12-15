import { mergeVertices } from "./vendor/BufferGeometryUtils.js";
import * as THREE from "three";
import { GLTFLoader } from "./vendor/GLTFLoader.js";
import { OrbitControls } from "./vendor/OrbitControls.js";

const GROUP_STYLE = {
  bone: { color: 0xf2ecd4 },
  muscle: { color: 0xb02020 },
};
const AXES = ["X", "Y", "Z"];

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(devicePixelRatio);
renderer.localClippingEnabled = true;
document.body.append(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x242a34);
scene.add(new THREE.HemisphereLight(0xe4eeff, 0xb2a394, 1.15));
const keyLight = new THREE.DirectionalLight(0xfff2df, 2.45);
keyLight.position.set(-3, 5, 3);
const rim = new THREE.DirectionalLight(0xc3dfff, 2);
rim.position.set(3, 2, -3);
scene.add(keyLight, rim);

const camera = new THREE.PerspectiveCamera(35, 1, 0.01, 1000);
const controls = new OrbitControls(camera, renderer.domElement);

function resize() {
  renderer.setSize(innerWidth, innerHeight);
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
}
addEventListener("resize", resize);
resize();

const params = new URLSearchParams(location.search);
const preview = params.get("preview") === "1";
document.getElementById("panel").hidden = preview;
const gltf = await new GLTFLoader().loadAsync(params.get("src"));
scene.add(gltf.scene);

const box = new THREE.Box3().setFromObject(gltf.scene);
const center = box.getCenter(new THREE.Vector3());
const extent = box.getSize(new THREE.Vector3());
const size = extent.length();
const grid = new THREE.GridHelper(size * 3, 40, 0x586270, 0x373f4a);
grid.position.set(center.x, box.min.y, center.z);
scene.add(grid);
const span = Math.max(extent.y, extent.x / camera.aspect);
const distance = 0.54 * span / Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) + extent.z / 2;
camera.near = size / 1000;
camera.far = size * 100;
camera.updateProjectionMatrix();
controls.target.copy(center);
camera.position.copy(center).add(new THREE.Vector3(0, 0, distance));
controls.update();

const $ = (id) => document.getElementById(id);

if (!preview) {
  const key = "camera:" + params.get("view");
  const saved = JSON.parse(sessionStorage.getItem(key));
  controls.saveState();
  if (saved) {
    camera.position.fromArray(saved.position);
    controls.target.fromArray(saved.target);
    controls.update();
  }
  controls.addEventListener("change", () => sessionStorage.setItem(key, JSON.stringify({
    position: camera.position.toArray(), target: controls.target.toArray(),
  })));
  $("fit").onclick = () => controls.reset();
}

$("wire").onclick = () => {
  gltf.scene.traverse((o) => {
    for (const m of [o.material].flat()) if (m) m.wireframe = !m.wireframe;
  });
};

// Layers: meshes grouped by the name prefix before the first separator.
const groups = new Map();
function clay(o) {
  // Weld UV seams and split face normals before averaging the clay surface.
  const geometry = o.geometry.clone();
  geometry.deleteAttribute("normal");
  geometry.deleteAttribute("uv");
  o.geometry = mergeVertices(geometry, 1e-6 * size);
  o.geometry.computeVertexNormals();
  o.material = new THREE.MeshStandardMaterial({ color: 0xe0cbb9, roughness: 0.7 });
  const name = o.name || o.parent?.name || "mesh";
  const [prefix, rest] = name.split(/_(.*)/s);
  const key = rest === undefined ? "other" : prefix.toLowerCase();
  o.material.side = THREE.DoubleSide;
  if (GROUP_STYLE[key]) o.material.color.setHex(GROUP_STYLE[key].color);
  return { mesh: o, name, key };
}

gltf.scene.traverse((o) => {
  if (!o.isMesh) return;
  const member = clay(o);
  if (!groups.has(member.key)) groups.set(member.key, []);
  groups.get(member.key).push(member);
});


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
  const group = add(layersEl, "details", { className: "group", open: false });
  const head = add(group, "summary");
  const memberBoxes = [];
  checkbox(head, `${key} (${members.length})`, true, (on) => {
    for (const { mesh, input } of memberBoxes) {
      mesh.visible = on;
      input.checked = on;
    }
  });

  const slider = add(add(group, "label", { className: "opacity", textContent: "不透明度 " }), "input", {
    type: "range", min: 0, max: 1, step: 0.01, value: 1,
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

const peak = params.get("peak");
const marker = $("marker");
$("peak").hidden = !peak;
$("peak").onclick = () => {
  $("peak").classList.toggle("active");
  render();
};
function render() {
  renderer.render(scene, camera);
  marker.hidden = !gltf.scene.visible || !$("peak").classList.contains("active");
  if (!marker.hidden) {
    const p = new THREE.Vector3(...peak.split(",").map(Number)).project(camera);
    marker.style.left = (1 + p.x) * 50 + "%";
    marker.style.top = (1 - p.y) * 50 + "%";
  }
}

const compare = $("compare");
compare.hidden = !params.has("previous");
let previous;
compare.onclick = async () => {
  if (!previous) {
    compare.disabled = true;
    try {
      previous = (await new GLTFLoader().loadAsync(params.get("previous"))).scene;
      previous.traverse(o => { if (o.isMesh) clay(o); });
      scene.add(previous);
    } catch {
      compare.textContent = "上一版不可用";
      return;
    }
    compare.disabled = false;
  }
  previous.visible = gltf.scene.visible;
  gltf.scene.visible = !previous.visible;
  for (const id of ["wire", "peak", "layers", "section"]) $(id).hidden = previous.visible || (id === "peak" && !peak);
  compare.textContent = previous.visible ? "上一版 · 返回当前" : "对比上一版";
  compare.classList.toggle("active", previous.visible);
  render();
};
controls.addEventListener("change", render);
addEventListener("resize", render);
$("panel").addEventListener("input", render);
$("panel").addEventListener("change", render);
$("wire").addEventListener("click", render);
render();
