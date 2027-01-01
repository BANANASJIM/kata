# Neutral parts

A smooth mannequin in three cages of quads with named lines. They come from **Body Female - Realistic** by Dan Ulrich in the [Human Base Meshes](https://download.blender.org/demo/asset-bundles/human-base-meshes/) 1.4.1 of Blender Studio, which are free for any use under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). So are these parts.

| Asset | What it is | What we changed |
| --- | --- | --- |
| `body.neutral` | Torso, arms and legs, without hands, feet and head | Cut off at neck (30 points), wrists (20) and ankles (18). New quads with named lines, the same on both sides. Arms raised to 45°, neck set upright |
| `hand.neutral` | Left hand | New finger rows and nails, wrist opening, named lines. Fingers about a fifth thinner, palm and wrist narrower. Fingers closer together and slightly bent |
| `foot.neutral` | Left foot | New toes and nails, ankle opening, named lines, level stand |

The body keeps the proportions of the original mesh. We changed only its pose, to numbers that suit a start: 45° is halfway between arms that hang and arms straight out, and a level neck is easy to join to a head. It is not shaped after any character. The changes to the hand are factors written by hand, not measures of another hand.

| Proportion of `body.neutral` | |
| --- | --- |
| Height of the original with its head | 1,639 mm |
| Floor to the neck opening | 1,426 mm |
| Floor to the top of the gap between the legs | 761 mm, 46 % of the height |
| Floor to the armpits | 1,210 mm |
| Width at the hips, at the waist, between the armpits | 356, 229 and 304 mm |

The scripts go by the point IDs, line names and face order of these cages. Keep them if you make a version of your own.
