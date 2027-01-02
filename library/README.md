# Base models

What comes with Kata to start from: three heads, a hand, a foot, three bodies and a hairstyle. Each is a recipe, so you can open it, move its lines and keep the result. `kata.Library("library")` finds them from the root of the repository. More heads, hands, feet and bodies, and clothes, are in [kata-presets](https://github.com/BANANASJIM/kata-presets).

| Open | What it is | Cage to change |
| --- | --- | --- |
| `head.start_nelly` | The head to begin with: a slim face, narrow eyes, a fine nose, ears with folds | `start/cage` |
| `head.start_haniel` | A round, young face with large eyes | `start/cage` |
| `head.start_changli` | A small, grown-up head with narrow eyes | `start/cage` |
| `hair.start_changli` | A high ponytail with two braids, in four layers on the head of Changli | the lines of the locks, as in [kata-hair](../.agents/skills/kata-hair/SKILL.md) |
| `hand.start` | A left hand with long nails and slightly bent fingers. The same as `hand.start_zankou` | `start/cage` |
| `foot.start` | A left foot that stands level | `foot/cage.L` |
| `body.start` | The body to begin with. The same as `body.start_daffodill` | `body/cage`, smooth in `body/skin` |
| `body.start_daffodill` | Even proportions, legs close together, heels slightly raised | as above |
| `body.start_zhuang` | Slender, with long arms and legs, heels raised | as above |
| `body.start_feixiao` | Sturdy, on flat feet | as above |

Everything is static at first: no eyeballs, skeleton or materials. `rig.body` gives a body a skeleton, weights and shapes for the shoulders in one call. `rig.character` does the same and puts a head on the body first, and `rig.on_head` takes hair, eyes or a hat along. `rig.strands` then hangs long hair or ribbons on springs. [kata-rig](../.agents/skills/kata-rig/SKILL.md) tells how to use and change them. The heads are bare and have teeth and a tongue. Metres, +Y up, the front looks along +Z. The bodies are smooth mannequins without a head. A head has its own scale and the chin at y = 0. Both end in a ring of 30 points, by which `rig.character` fits one to the other.

The README of Kata has [an example](../README.md#start-from-a-base-model) that opens a head and moves one line. Hands, feet and bodies work the same way: put the name of the cage in place of `start/cage`, and leave out `mirror`. `surface.subd_curves(cage)["curves"]` lists the lines there are. To keep the result, call `kata.save(character, "Mine.kata", cache="none")`. To keep a recipe for reuse, put your own folder first, as in `kata.Library("my-library", "path/to/kata/library")`: new assets go there.

## What the recipes are built from

`head.start` is the common ground of the heads: the same points and named lines, in a plain shape that no one should begin with. `head.seed`, `head.finish` and `head.uv` make it, `head.ear_plain` and `head.static_clearance` finish the heads that are drawn on it, and `head.skin` gives their smooth surface. `hand.neutral`, `foot.neutral` and `body.neutral` are the cages that hands, feet and bodies are drawn on. A fit to a reference begins with them, because they have the least form of their own. `curve.network` pulls a cage to its drawing. Each `arrays` holds the points of one drawing. The scripts of the skills go by the point IDs, line names and face order of these cages.

## Where they come from

Each `asset.json` names source, author and license.

| Part | Based on | License |
| --- | --- | --- |
| `head.start*`, `hair.start_changli` | [Anime Head Base Mesh](https://sketchfab.com/3d-models/anime-head-base-mesh-58e291934379438584012d09faefedf6) by [MarFab](https://sketchfab.com/d00lbum), named [Coniser](https://sketchfab.com/coniserojas) in the download. We changed it: a new mesh, other proportions, new mouth, ears and UVs. The original mesh is not included. The layers and the taper of the hair follow [three-line-hair](https://github.com/YILING0013/three-line-hair) by YILING0013 (MIT) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `body.*`, `hand.*`, `foot.*` | Body Female - Realistic by Dan Ulrich, in the [Human Base Meshes](https://download.blender.org/demo/asset-bundles/human-base-meshes/) 1.4.1 of Blender Studio, CC0. We changed it: new quads with named lines, new fingers, toes and nails, arms raised, neck upright | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |
| All other `head.*`, `curve.network`, `rig.*` | Our own code | MIT |

While drawing we studied characters, and measured models of them. Only curves read from our own surfaces are kept, never a mesh, UVs, weights or textures of a game.

| Recipe | Character | From |
| --- | --- | --- |
| `head.start_nelly` | Nelly | Neverness to Everness |
| `head.start_haniel` | Haniel | Neverness to Everness |
| `head.start_changli`, `hair.start_changli` | Changli, her skull after Lacrimosa (Neverness to Everness) | Wuthering Waves |
| `head.start` | The lines of the face come from an earlier head of ours after Ashley | Silver Palace |
| `hand.start_zankou` | Zankou | Neverness to Everness |
| `body.start_daffodill` | Daffodill | Neverness to Everness |
| `body.start_zhuang` | Zhuang Fangyi | Arknights: Endfield |
| `body.start_feixiao` | Feixiao, a model by dbn-models | Honkai: Star Rail |

`foot.start` and the three cages are not made after a character. The characters belong to their publishers, and none of them is connected to Kata.
