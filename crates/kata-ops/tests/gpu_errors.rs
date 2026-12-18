use kata_kernel::PoseError;
use kata_ops::Error;

#[test]
fn gpu_failures_carry_the_gpu_code_and_pose_errors_stay_input() {
    let missing = kata_gpu::Error("only the software adapter llvmpipe was found".into());
    assert_eq!(Error::from(missing.clone()).problem().code, "gpu");
    assert_eq!(Error::from(PoseError::Gpu(missing)).problem().code, "gpu");
    let unmapped = PoseError::Unmapped {
        pose: "wave".into(),
        names: vec!["arm".into()],
    };
    assert_eq!(Error::from(unmapped).problem().code, "invalid_input");
}
