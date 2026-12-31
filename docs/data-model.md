# Data model

The terms used everywhere in Kata, and the rule that turns a recipe into a character. For the reasons behind them see [overview.md](overview.md). For calls and signatures use `kata.spec()`.

## Four things

| Thing | What it is |
| --- | --- |
| **Value** | Immutable data of four kinds: `Geometry`, `Skeleton`, `Image` and `Data` (anything that can be written as JSON, with arrays). An edit returns a new value. |
| **Asset** | Content in a `Library`, found by ID and version. A version never changes. An asset carries its source, author and license. |
| **Algorithm** | A function from values and parameters to values, with an optional report. Built-in ones and an agent's own work the same way. |
| **Step** | One entry of a recipe: an algorithm and its version, its parameters, the slots it reads and the slots it writes. |

A **character** is a **recipe**, which is an ordered list of steps, together with a **store** and a `Library`. The store holds what is too large for the recipe's text, the values that were frozen, and the cache.

A **slot** is a named place in a character that holds one value. A slot that holds a `Geometry` is a **part**. A recipe can also **use** a **shared recipe** from the `Library`, which expands into steps before anything is computed. A use can put its slots under a **prefix**. Materials and images named inside a value that the recipe loads or keeps follow it, if the recipe itself writes that slot or declares it as an outer one. Other names stay, and so do the keys of a mapping.

```mermaid
flowchart LR
  L[("Library<br/>assets by ID and version")] --> E
  R["Recipe<br/>ordered steps and uses"] --> E["Evaluate"]
  S[("Store<br/>large parameters, frozen values, cache")] <--> E
  E --> C["Character<br/>slot → value"]
  C -->|"camera and look"| P["Picture"]
  C -->|"with a list of what is lost"| X["GLB, VRM, OpenUSD, MaterialX"]
  P --> A["Agent"]
  E -->|"receipt"| A
  A -->|"edits"| R
```

A **receipt** comes with every change. It lists the slots that differ, the steps that ran or are pending, the reports and the warnings. Every step report has a `warnings` list, empty when there is nothing to flag. A step that returns no report still has none.

An edit builds the new values. If the previous character was only partly evaluated, reading `receipt.changed[slot]` can run the old steps for that slot. Listing all changes or printing the receipt checks every difference. If an old step fails, the receipt says that the earlier value cannot be rebuilt. The receipt marks unavailable earlier warnings as unknown. Use `kata.compare(before, after)` for the full warning comparison.

The saved form of a character is its recipe and store. GLB and the other formats are exports: they cannot hold everything, and the report lists what was dropped.

## Where familiar words live

| Word | In Kata |
| --- | --- |
| Bone, muscle, skin surface, eyeball, garment, hair card, control cage, guide curve | A part |
| Region, landmark, morph, skin weight, stiffness, crease, UV | An attribute of a `Geometry` |
| Joint | A row of a `Skeleton` |
| Material, texture | A `Data` value in `material/<name>`, an `Image` in `image/<name>` |
| Connection between parts | One step that binds and one that follows |
| Hand edit, simulation, bake | A step |
| Preset, hairstyle, garment pattern | A shared recipe |

A new word should find its place in this table's right column. If it seems to need a fifth kind of value or a new kind of object, discuss the design first.

Things refer to each other by asset ID and version, step ID, slot path, stable element ID or name, never by pointer or by position in a list. References therefore survive saving, reordering and edits to the topology.

## Attributes

A `Geometry` stores its data as columns on points, corners, faces, edges and the whole. `python/kata/core/attributes.json` gives each column its type and says how it is carried when the mesh is cut, joined, mirrored or moved. Every edit reads that one table, so an edit does not need to know which columns exist.

## One recompute rule

`python/kata/core/evaluate.py` computes a character from a recipe. Making a part follow its support (the part it is attached to), keeping a hand edit, preview, undo and rebuilding from nothing are all this one rule.

- **Reads say when.** `kata.At(slot, step)` reads a slot as it was after that step, or just before the reading step if none is named. `kata.Live(slot)` reads the latest value, so the step runs again whenever that slot changes. A step that rewrites its own slot starts from the value just before it.
- **A fingerprint decides what runs.** It covers the algorithm, its code, its parameters and the fingerprints of what it reads. Kata knows it without running anything, which is what makes preview cheap. A step whose fingerprint is in the cache does not run.
- **The cache never changes a result.** Without it, the character takes longer to open and looks the same.
- **Pending: a step whose code or asset is missing.** It is passed over, its slot keeps the value from before, and the character still opens. The warnings name what is missing.
- **A warning is about one result.** `Character.warnings` holds those about results that still stand in a slot, and `Character.earlier_warnings` the others, with the steps that wrote those slots since. The recipe alone decides which is which. Whether a later step mended the matter takes a look or a new measurement.
- **Freeze: keep a value.** The step gives that value whatever changes before it, until it is unfrozen. A value made elsewhere enters a pending step this way.
- **Refused before anything runs:** live reads that form a cycle, a read of a slot or step that does not exist at that point, and a recipe whose own data is missing, such as a stored parameter, a frozen value or a shared recipe.
- **Refused on the way:** a value of the wrong kind, such as a `Skeleton` where a `Geometry` is needed. Kata sees it when it gets to that step, so steps before it may already have run. An algorithm that raises an error stops there too.

A change that is refused or fails returns no new character. The old one stays as it was.

Two results count as the same when they look the same from the same camera. Kata does not promise byte-identical results.
