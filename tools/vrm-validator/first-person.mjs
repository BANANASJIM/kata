import { readFileSync } from "node:fs";
import { VRMLoaderPlugin } from "@pixiv/three-vrm";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

const loader = new GLTFLoader().register((parser) => new VRMLoaderPlugin(parser));
const bytes = readFileSync(process.argv[2]);
const asset = await loader.parseAsync(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length), "");
const annotations = asset.userData.vrm.firstPerson.meshAnnotations.flatMap(({ meshes, type }) =>
  meshes.map((mesh) => ({ node: asset.parser.associations.get(mesh).nodes, type })),
);
process.stdout.write(JSON.stringify(annotations.sort((a, b) => a.node - b.node)));
