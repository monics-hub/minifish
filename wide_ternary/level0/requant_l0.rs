// Level 0 export: linrock's training/requant-HL64.rs with folders from the environment.
// Writes $L0_OUT/HL64-qa101-qb160-L0.nnue (bullet save_quantised layout, QA=101, QB=160).
use bullet_lib::{inputs, optimiser, outputs, Activation, Loss, TrainerBuilder};

const HIDDEN_SIZE: usize = 64;
const QA: i16 = 101;
const QB: i16 = 160;

fn main() {
    let out = std::env::var("L0_OUT").unwrap_or("checkpoints".to_string());
    let mut trainer = TrainerBuilder::default()
        .quantisations(&[QA, QB])
        .optimiser(optimiser::AdamW)
        .loss_fn(Loss::SigmoidMPE(2.6))
        .input(inputs::ChessBucketsMirrored::new([0; 32]))
        .output_buckets(outputs::Single)
        .feature_transformer(HIDDEN_SIZE)
        .activate(Activation::SCReLU)
        .add_layer(1)
        .build();
    trainer.load_from_checkpoint(&format!(
        "{}/HL64-hm--S2-T77nov-T79-wdl-pdist-see-ge0-lr125--S1-UHO-no-wm-lr15-pdist-re2-120/", out));
    let path = format!("{}/HL64-qa{}-qb{}-L0.nnue", out, QA, QB);
    let _ = trainer.save_quantised(&path);
    println!("{}", path);
}
