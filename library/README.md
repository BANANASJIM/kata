# Base models

What comes with Kata to start from: a head, a hand, a foot and three bodies. Each is a recipe, so you can open it, move its lines and keep the result. `kata.Library("library")` finds them from the root of the repository. More heads, hands, feet and bodies, and hair and clothes, are in [kata-presets](https://github.com/BANANASJIM/kata-presets).

| Open | What it is | Cage to change |
| --- | --- | --- |
| `head.start` | A bare head with eye openings, lips, nose and ears, teeth and a tongue. Chin to crown 197 mm | `start/cage` |
| `hand.start` | A left hand with long nails and slightly bent fingers. The same as `hand.start_zankou` | `start/cage` |
| `foot.start` | A left foot that stands level | `foot/cage.L` |
| `body.start` | The body to begin with. The same as `body.start_daffodill` | `body/cage`, smooth in `body/skin` |
| `body.start_daffodill` | Even proportions, legs close together, heels slightly raised | as above |
| `body.start_zhuang` | Slender, with long arms and legs, heels raised | as above |
| `body.start_feixiao` | Sturdy, on flat feet | as above |

Everything is static: no eyeballs, hair, skeleton or materials. Metres, +Y up, the front looks along +Z. The bodies are smooth mannequins without a head. A head has its own scale and the chin at y = 0, so scale and move it before you join it to a neck. Both end in a ring of 30 points.

The README of Kata has [an example](../README.md#start-from-a-base-model) that opens the head and moves one line. It works the same way for the others: put the name of the cage in place of `start/cage`, and leave out `mirror`. `surface.subd_curves(cage)["curves"]` lists the lines there are. To keep the result, call `kata.save(character, "Mine.kata", cache="none")`. To keep a recipe for reuse, put your own folder first, as in `kata.Library("my-library", "path/to/kata/library")`: new assets go there.

## What the recipes are built from

`head.seed`, `head.finish`, `head.uv` and `head.skin` make the head and its smooth surface. `hand.neutral`, `foot.neutral` and `body.neutral` are the cages that hands, feet and bodies are drawn on, and `curve.network` pulls a cage to its drawing. Each `arrays` holds the points of one drawing. The scripts of the skills go by the point IDs, line names and face order of these cages.

## Where they come from

Each `asset.json` names source, author and license.

| Part | Based on | License |
| --- | --- | --- |
| `head.start` | [Anime Head Base Mesh](https://sketchfab.com/3d-models/anime-head-base-mesh-58e291934379438584012d09faefedf6) by [MarFab](https://sketchfab.com/d00lbum), named [Coniser](https://sketchfab.com/coniserojas) in the download. We changed it: a new mesh, other proportions, new mouth, ears and UVs. The original mesh is not included | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `body.*`, `hand.*`, `foot.*` | Body Female - Realistic by Dan Ulrich, in the [Human Base Meshes](https://download.blender.org/demo/asset-bundles/human-base-meshes/) 1.4.1 of Blender Studio, CC0. We changed it: new quads with named lines, new fingers, toes and nails, arms raised, neck upright | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |
| `head.seed`, `head.finish`, `head.uv`, `head.skin`, `curve.network` | Our own code | MIT |

While drawing we studied characters, and measured models of them. Only curves read from our own surfaces are kept, never a mesh, UVs, weights or textures of a game.

| Recipe | Character | From |
| --- | --- | --- |
| `head.start` | The lines of the face come from an earlier head of ours after Ashley | Silver Palace |
| `hand.start_zankou` | Zankou | Neverness to Everness |
| `body.start_daffodill` | Daffodill | Neverness to Everness |
| `body.start_zhuang` | Zhuang Fangyi | Arknights: Endfield |
| `body.start_feixiao` | Feixiao, a model by dbn-models | Honkai: Star Rail |

`foot.start` and the three cages are not made after a character. The characters belong to their publishers, and none of them is connected to Kata.
