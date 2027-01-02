# Why Kata works the way it does

Kata is a Python library for building anime-style humanoid characters. The one calling it is an agent that writes code. This page explains the ideas behind it. [data-model.md](data-model.md) explains the terms and the recompute rule, [architecture.md](architecture.md) how the code is divided, and [CONTRIBUTING.md](CONTRIBUTING.md) how to land a change.

## The problem

An agent can already reason about space and write geometry code. What it lacks is a place to work. Modeling software is made for a person who looks at a viewport and moves a mouse. An agent driving it through scripts cannot read all of the data, and does not see what each step did to the model.

Kata starts from the other side: what would modeling software look like if its only user wrote code? Everything on the model can be read and written as data. Every change answers with a receipt, which lists what changed and what ran, and with a picture when asked. Every tool can be looked up, and an error says what went wrong and what to do next.

The goal is a character at the level of a shipped game, in a few rounds of work: from a turnaround sheet, photos or an existing model to one that looks good and natural, is clearly that character, has a sound structure, and carries the rig and skin the next tool needs.

## A character is a list of steps, not a mesh

Making a character does not go in a straight line. The legs turn out too short after the clothes are on. The eyes need moving after the lashes are done. If the result is a mesh, each such discovery means redoing what came after it.

So Kata stores how the character was made. A character is a recipe of ordered steps, and the mesh is what the recipe evaluates to. Change one step, and the steps that depend on it run again. The rest is reused.

![The same muscle on a short and a long bone, with the same raised ring in both](images/recompute.png)

This recipe ([script](../tools/dev/recompute_figure.py)) loads a bone and a muscle. Then come four steps: `bind` attaches the muscle to the bone as both are now, `length` stretches the bone, `follow` moves the muscle to where the stretched bone takes it, and `ring` raises a ring on the muscle by hand. On the left `length` does nothing yet.

On the right only one parameter differs: `c.revise("length", scale=[1, 1.3, 1])`. `follow` and `ring` ran again and `bind` did not. The ring is still there, because a hand edit is just a later step. The order matters: a change made before `bind` would be part of what the muscle was attached to, and it would stay where it was.

Several other things come for free. Undo is the older character, since a change returns a new one. Two variants are two variables. Before a slow change, `c.plan(...)` says which steps would run.

Houdini works in a similar way. The difference is that Kata's steps are combined in code rather than in a node graph, because code is what its user writes.

This has a price. A step may read only what it declares, or Kata could not tell when to run it again. Work done in a script outside the recipe does not follow later changes. We accept both, since changing your mind late is the normal case.

## The picture decides

A character can score better on every measurement and still look worse. The final judgment is therefore visual: from the front, side, back and in between, beside finished commercial models under the same light and camera. Comparing with your own earlier draft shows only that something changed.

That is why Kata has its own renderer. It places the model in the same camera as a reference, so the two can be laid over each other. A pixel can be traced back to the part, the points and the step that made it.

```mermaid
flowchart LR
  R["Change a step"] --> P["Render from the camera<br/>of the reference"]
  P --> J["Compare the two"]
  J -->|"what looks wrong"| T["Pick a pixel:<br/>part, points, step"]
  T --> R
```

Measurements are there to find the cause of something you can see. Kata reports them, together with warnings, and does not say pass or fail. The agent decides what to do, and a person has the last word on whether the character is good.

Its renders are for this loop. Final images come from Blender or a game engine, which do that better, from an exported file.

## Structure before surface

Several shapes can suit a character, but the structure underneath has to be right. A skin that only looks right standing still gives itself away when an arm goes up.

Kata therefore treats a body as objects connected to each other: bones, muscles, soft parts and skin, some rigid and some not. How muscle carries the skin in a pose can be simulated and then baked into a form other tools can play back: skin weights, helper bones (extra joints that exist only to move the skin well) and corrective shapes (offsets that repair the skin in a given pose). The objects and connections are general. Bones and muscles are one use of them.

## Tools do not know the character

It is tempting to fix a chin with a function that fixes that chin. The next character then needs another one, and the library becomes a pile of exceptions in which nobody finds the general tool. So the line is drawn like this:

- **What runs the recipe, and general geometry and simulation code,** know no body part.
- **Tools that are about the body live in domain code** for anatomy, faces, hair and clothes. They belong in Kata as long as they hold for every humanoid, such as how to fit a muscle or measure a face.
- **One character's coordinates and patches stay out.** They belong in that character's recipe.

An agent's own algorithm is the same kind of thing as a built-in one. It is saved with a version, cached, traced and reported in the same way. If Kata lacks a tool, the agent writes one and goes on. Kata does not sandbox this code, so open recipes and libraries only from sources you trust.

## Tools and knowledge

General tools are only half of what an agent needs. Algorithms give it abilities: change proportions, pose, simulate, bake. They do not tell it where a muscle attaches, or which starting shape of a face already looks good. An agent does not know this by itself.

That knowledge comes as data. **Presets** are ready recipes for a base body, a starting head or a pair of eyes. **Reference data** is what we distill from finished work, such as how such faces are proportioned. Tools and presets together are what Kata is meant to deliver.

The two stay apart in the code. A preset is a recipe like any other, to use, change or ignore, and no tool assumes a particular one. This repository holds the tools and a few models to start from: three heads, a hand, a foot, three bodies and a hairstyle, in [`library/`](../library/README.md). More of each, and clothes, are in [kata-presets](https://github.com/BANANASJIM/kata-presets).

## One mechanism instead of many

Bodies, eyes, hair and clothes could each have their own objects and their own rules for updating. Kata has none of that. There are four kinds of value, one kind of step and one recompute rule, and every part of a character is expressed with them.

This makes a few things longer to write. In return an agent learns one model once, and a feature such as preview, or freezing a step so that it keeps its value, is written once instead of once per kind of part.

## Mature libraries first

Geometry processing, physics and file formats have good libraries already. Kata picks one for each job where it can, and connects each in one place: geometry-central for paths on surfaces, Gmsh for tetrahedra, MaterialX for materials, OpenUSD for scenes. Soft bodies and cloth have two solvers, Stark on the CPU and libuipc in the optional CUDA environment. One file chooses between them, so the rest of Kata does not depend on either. We write our own only when none fits. The language of a library is not a reason to rewrite it.

## What Kata leaves out on purpose

| Not in Kata | Why |
| --- | --- |
| A fixed pipeline | The agent chooses the way for each character. Kata offers parts to combine. |
| Things an agent does well by itself | A tool for them would only be one more thing to learn. |
| Quality scores and gates | A number that passes gets mistaken for a character that looks good. |
| A modeling GUI, a node editor, a command line, a language of its own | The user writes Python. The page in `board/` only shows the work as it happens and changes nothing. |
| Animation | Kata ends at rig and skin. Motions are used only to test them. |
| Polygon reduction, levels of detail and other engine optimization | Later tools do this, and it should not shape the source model. |
| Non-humanoids and other styles | The anatomy, names and tools here are built for anime-style humanoids. |
| Compatibility layers for old interfaces | Two ways to do one thing mislead an agent, which uses whichever it finds. Interfaces change, so pin the commit or version you use. |
