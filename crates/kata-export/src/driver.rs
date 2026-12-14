use super::{Error, Kind, Manifest, entry};
use kata_lib::{gltf::Built, vrm::constraint};
use kata_model::PartTree;

pub fn write(tree: &PartTree, built: &mut Built, manifest: &mut Manifest) -> Result<(), Error> {
    let drivers = &tree.relations.drivers;
    if drivers.is_empty() {
        return Ok(());
    }
    let rig = tree
        .skeleton
        .as_ref()
        .ok_or_else(|| Error::Input("drivers need a skeleton".into()))?;
    kata_kernel::driver::apply(rig, &mut rig.clone(), drivers).map_err(Error::Input)?;
    let node = |name: &str| built.joint_nodes[rig.index(name).expect("validated driver joint")];
    for (target, driver) in drivers {
        if driver.extrapolates() {
            return Err(Error::Input(format!(
                "VRM driver {target} extrapolates with weight {}. Bake its animation or supply a weight in [0,1]",
                driver.weight
            )));
        }
        built.root["nodes"][node(target)]["extensions"][constraint::NAME] =
            constraint::encode(node(&driver.source), driver);
        entry(
            manifest,
            Kind::Converted,
            format!("driver {target}"),
            format!("{} from {}", constraint::NAME, driver.source),
        );
    }
    Ok(())
}
