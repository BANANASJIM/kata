import kata
from kata_base import makehuman
from kata_base.anime.build import character as anime_character
from kata_base.fetch import fetch
from kata_base.manifest import Data, Params, resolve
from kata_base.retarget import reshape
from kata_base.vocabulary import annotate


def source(manifest: Data, params: Params) -> kata.Character:
    root = fetch(manifest)
    if manifest["source"].s("kind") == "makehuman":
        return makehuman.character(manifest, root, params)
    character, _ = kata.load(root / manifest["source"].s("file"))
    return character


def build(manifest: Data, params: Params) -> kata.Character:
    if manifest["source"].s("kind") == "anime":
        return anime_character(manifest.with_params(params))
    humanoid = manifest["humanoid"]
    keep = set(humanoid["bones"].raw().values()) | set(humanoid.names("keep"))
    reference = annotate(kata.prune_joints(source(manifest, resolve(manifest, {})), sorted(keep))[0], manifest)
    path = manifest["vocabulary"].s("part")
    labelled = reference.part(path)
    character = reshape(kata.prune_joints(source(manifest, params), sorted(keep))[0], manifest, params)
    part = character.part(path).replace(regions=labelled.regions, landmarks=labelled.landmarks)
    return character.with_part(path, part)
