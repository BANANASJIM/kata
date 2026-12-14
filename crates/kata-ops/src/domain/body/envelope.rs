#![expect(
    clippy::suboptimal_flops,
    reason = "keep the sums of independent anatomical fields in authoring order"
)]

use glam::{Vec2, Vec3};

use super::design::{Form, Layer, Layout};

pub struct Surface<'a> {
    pub form: &'a Form,
    pub layout: &'a Layout,
    pub controls: &'a Layer,
    pub pelvis: f32,
}

pub fn ramp(x: f32, [a, b]: [f32; 2]) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

pub fn bell(x: f32, [center, span]: [f32; 2]) -> f32 {
    (-((x - center) / span).powi(2)).exp()
}

fn mix(a: f32, b: f32, weight: f32) -> f32 {
    a + (b - a) * weight
}

impl Surface<'_> {
    // Separate the radius and the sagittal centre. The small of the back
    // reaches its deepest point below the narrowest transverse section.
    fn section(&self, height: f32, lateral: f32, front_axis: f32) -> Vec3 {
        let (form, layout, ctrl) = (self.form, self.layout, self.controls);
        let y = height - layout.waist_center - form.waist_height / form.trunk;
        let (span, width, depth, offset) = if y < 0.0 {
            (layout.hip_span, form.pelvis_width, form.pelvis_depth, layout.hip_offset)
        } else {
            let rise = ramp(height, layout.upper_rib);
            let width =
                form.rib_width * mix(1.0, layout.rib_crown, rise) + ctrl["rib.flare"] * bell(height, layout.arch);
            let offset =
                layout.rib_offset - (height - layout.chest_center) * form.trunk * ctrl["rib.tilt"].to_radians().tan();
            (layout.rib_span, width, form.rib_depth + ctrl["rib.depth"], offset)
        };
        let outer = 1.0 - bell(y, [0.0, span * ctrl["waist.span"]]);
        let deep = 1.0 - bell(y, [0.0, layout.depth_span * ctrl["waist.span"]]);
        let x = lateral * mix(form.waist_width, width, outer) / 2.0;
        let z = front_axis * mix(form.waist_depth, depth, deep) / 2.0 + mix(layout.waist_offset, offset, deep);
        Vec3::new(x, self.pelvis + height * form.trunk, z)
    }

    // The footprint lives along the rib arc. The long upper slope and round
    // lower pole meet at the apex. Only the lower crescent indents the wall.
    fn breast(&self, height: f32, lateral: f32, front_axis: f32) -> Vec3 {
        let (form, layout, ctrl) = (self.form, self.layout, self.controls);
        let volume = ctrl["breast.volume"];
        let arc = lateral.atan2(front_axis) * form.rib_width / 2.0;
        let radius = form.breast_root * ctrl["breast.width"];
        let u = (arc - f32::midpoint(form.breast_spacing, ctrl["breast.spacing"])) / radius;
        let vertical = ((height - layout.chest_center) * form.trunk - form.breast_height - ctrl["breast.height"])
            / form.breast_root;
        let top = vertical / (layout.upper_radius * ctrl["breast.upper_slope"]);
        let bottom = vertical / ctrl["breast.lower_pole"];
        let lateral_energy = layout.breast_spread * u * u;
        let lower = bottom.min(0.0).powi(2);
        let upper = top.max(0.0).powi(2);
        let pole = (-lateral_energy - upper - lower * (1.0 + layout.lower_roundness * (lower + lateral_energy))).exp();
        let root = 1.0 - bell(arc, [0.0, ctrl["breast.sternal_band"]]);
        let tail = ctrl["breast.tail"] * bell(lateral, layout.tail) * bell(height, layout.tail_axis);
        let imf = bell(bottom, [-1.0 + layout.fold_lift * u * u, layout.fold_width])
            * (-u * u).exp()
            * ramp(u, layout.medial_fade);
        let yaw = ctrl["breast.yaw"].to_radians();
        let pitch = ctrl["breast.pitch"].to_radians();
        let direction = Vec3::new(yaw.sin() * pitch.cos(), pitch.sin(), yaw.cos() * pitch.cos());
        let projection = form.breast_projection * pole;
        let down = ctrl["breast.drop"] * pole;
        let extra = tail - ctrl["breast.fold"] * imf;
        (projection * direction + Vec3::new(0.0, -down, extra)) * root * volume
    }

    fn abdomen(&self, point: Vec3, height: f32, lateral: f32) -> f32 {
        let (form, layout, ctrl) = (self.form, self.layout, self.controls);
        let arc = height + point.x * ctrl["rib.angle"].to_radians().tan() / form.trunk;
        let line = ctrl["abdomen.linea_alba"] * bell(height, layout.linea) * bell(point.x, [0.0, layout.linea_width]);
        let groin = ctrl["hip.inguinal"] * bell(height - lateral * layout.groin_incline, layout.inguinal);
        let crest = bell(height + layout.iliac_incline * (1.0 - lateral), layout.iliac);
        ctrl["rib.relief"] * bell(arc, layout.arch)
            - ctrl["rib.xiphoid"] * bell(height, layout.xiphoid) * bell(point.x, [0.0, layout.xiphoid_width])
            + form.abdomen * bell(height, layout.abdomen)
            + ctrl["abdomen.lower_pad"] * bell(height, layout.abdominal_pad) * (1.0 - lateral * lateral)
            - line
            - groin
            + ctrl["hip.asis"] * crest * bell(lateral, layout.asis_axis)
            + ctrl["waist.oblique"] * bell(height, layout.oblique) * bell(lateral, layout.oblique_axis)
            + form.sternum * bell(height, layout.sternum) * bell(point.x, [0.0, layout.sternal_width])
            + form.pectoral * bell(height, layout.sternum) * lateral
    }

    fn dorsal(&self, x: f32, height: f32, lateral: f32) -> f32 {
        let (layout, ctrl) = (self.layout, self.controls);
        let lumbar = bell(height, layout.lumbar);
        let blade = bell(
            lateral - (height - layout.blade[0]) * layout.blade_skew,
            layout.blade_axis,
        ) * bell(height, layout.blade);
        let line = bell(x, [0.0, layout.spine_width]);
        let pits = bell(x, [ctrl["back.dimple_spacing"] / 2.0, layout.dimple_width]) * bell(height, layout.sacrum);
        lumbar * (ctrl["back.lordosis"] + ctrl["back.furrow"] * line - ctrl["back.erector"] * bell(x, layout.column))
            - ctrl["back.scapula"] * blade
            + ctrl["back.dimples"] * pits
            - self.form.gluteus
                * bell(height, [0.0, layout.gluteal_span])
                * (1.0 - bell(x, [0.0, layout.sternal_width]))
    }

    pub fn trunk(&self, base: Vec3, [x, z, t, support]: [f32; 4]) -> Vec3 {
        if support <= 0.0 {
            return Vec3::ZERO;
        }
        let height = t / support;
        let (layout, ctrl) = (self.layout, self.controls);
        let axis = Vec2::new(x.abs(), z).normalize_or_zero();
        let (lateral, front_axis) = (axis.x, axis.y);
        let front = front_axis.max(0.0);
        let side = Vec3::new(base.x.abs(), base.y, base.z);
        let mut point = self.section(height, lateral, front_axis);
        point.x += lateral
            * lateral
            * (ctrl["waist.flank"] * bell(height, layout.flank)
                + ctrl["hip.crest"] * bell(height, layout.iliac)
                + ctrl["hip.pad"] * bell(height, layout.lateral_pad));
        point.z += self.abdomen(point, height, lateral) * front * front
            + self.dorsal(point.x, height, lateral) * front_axis.min(0.0).powi(2);
        point.y += ctrl["abdomen.navel_height"]
            * bell(height, layout.navel)
            * bell(point.x, [0.0, layout.navel_width])
            * front;
        if front_axis > 0.0 {
            point += self.breast(height, lateral, front_axis) * (1.0 - lateral.powi(4));
        }
        let upper = mix(
            ramp(height, layout.axilla_blend),
            ramp(height, layout.upper_blend),
            front_axis * front_axis,
        );
        let weight = ramp(height, layout.low_blend) * (1.0 - upper) * support;
        let collar = bell(height - layout.clavicle_sweep * lateral, layout.clavicle);
        let tendon = bell(
            lateral - (height - layout.tendon[0]) * layout.tendon_incline,
            layout.tendon_axis,
        ) * bell(height, layout.tendon);
        let mut delta = (point - side) * weight;
        delta.z += front
            * support
            * (1.0 - ramp(height, layout.neck_blend))
            * (collar
                * (ctrl["shoulder.clavicle"] * lateral
                    - ctrl["shoulder.notch"] * bell(side.x, [0.0, layout.notch_width]))
                + ctrl["neck.tendon"] * tendon);
        delta.x *= x.signum();
        delta
    }
}
