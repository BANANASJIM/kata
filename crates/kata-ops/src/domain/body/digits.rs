use glam::Vec3;

use super::envelope::{Surface, bell, ramp};

impl Surface<'_> {
    pub fn digit(&self, base: Vec3, [side, up, t, digit]: [f32; 4], dorsal: Vec3) -> Vec3 {
        let (layout, ctrl) = (self.layout, self.controls);
        let hand = digit < 0.0;
        let mirror = base.x.signum();
        if hand {
            let joint: f32 = layout.interphalangeal.iter().map(|&site| bell(t, site)).sum();
            let joint_relief = up
                .max(0.0)
                .mul_add(ctrl["hand.knuckle"], up.min(0.0).powi(2) * ctrl["hand.crease"]);
            let pad = up.min(0.0) * ctrl["hand.pad"] * bell(t, layout.finger_pad);
            let width = ctrl["hand.taper"] * side * (joint - bell(t, layout.finger_shaft));
            return Vec3::new(dorsal.x * mirror, dorsal.y, 0.0) * joint.mul_add(joint_relief, pad) + Vec3::Z * width;
        }
        let Some((i, angle)) = layout.toe_angles.iter().enumerate().find(|(i, _)| {
            let id = f32::from(u16::try_from(*i + 1).expect("toe number"));
            (digit - id).abs() < 0.5
        }) else {
            return Vec3::ZERO;
        };
        let reach = if i == 0 {
            self.form.big_toe
        } else {
            self.form.lesser_toes
        };
        let bend = angle.mul_add(ctrl["foot.fan"], ctrl["foot.sweep"]).to_radians();
        let joint = up.max(0.0) * ctrl["foot.joint"] * bell(t, layout.toe_joint);
        let pad = ctrl["foot.pad"] * bell(t, layout.toe_pad);
        let shift = (reach * t).mul_add(bend.sin(), side * pad);
        let flexion = layout.toe_curl[i] * t * t * ctrl["foot.curl"];
        Vec3::new(
            mirror * shift,
            up.min(0.0).mul_add(pad, joint - flexion),
            reach * t * (bend.cos() - 1.0),
        ) * ramp(t, layout.toe_start)
    }
}
