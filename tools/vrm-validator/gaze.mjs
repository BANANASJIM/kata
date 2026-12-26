import { readFileSync } from "node:fs";
import { VRMLoaderPlugin } from "@pixiv/three-vrm";
import { Vector3 } from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

const [file, mesh, cases] = process.argv.slice(2);
const loader = new GLTFLoader().register((parser) => new VRMLoaderPlugin(parser));
const bytes = readFileSync(file);
const asset = await loader.parseAsync(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length), "");
const vrm = asset.userData.vrm;
const part = vrm.scene.getObjectByName(mesh);
const { attributes, morphAttributes } = part.geometry;

// Compare the relative normal sum before skinning, using the weights after VRM overrides.
const results = JSON.parse(cases).map(({ pitch, blink, happy }) => {
  vrm.lookAt.pitch = pitch;
  vrm.expressionManager.setValue("blink", blink);
  vrm.expressionManager.setValue("happy", happy);
  vrm.update(0);
  return Array.from({ length: attributes.normal.count }, (_, i) => {
    const normal = new Vector3().fromBufferAttribute(attributes.normal, i);
    for (const [j, weight] of part.morphTargetInfluences.entries()) {
      if (weight) normal.addScaledVector(new Vector3().fromBufferAttribute(morphAttributes.normal[j], i), weight);
    }
    return normal.toArray();
  });
});
process.stdout.write(JSON.stringify(results));
