# Autoresearch: mfseq-multiview-q512

Merged multifuture sequence encoder (mfseq) with multiview reconstruction.

- Base: feat/multiview-reconstruction (2-camera encoder + reconstruct-all loss)
- Added: future_frame_offsets=[1,2,3,4,5] from feat/multifuture-sequence-encoder
- quant_dim=512 (2048 total latent dims, proven ceiling on multiview base)
- future_frames=5 aligned with probe window (+0.008 validated)
- Export: final future latent only for probe compatibility

Hypothesis: mfseq joint encoding (+24.7% external on single-cam) combined with
multiview reconstruction (+34.5% external) should compound to give our best result.
