# Table 8. Raw classifier vector

Let Δ = |atan2(Cᵧ − Bᵧ, Cₓ − Bₓ) − atan2(Aᵧ − Bᵧ, Aₓ − Bₓ)| × 180/π. Each entry is min(Δ, 360° − Δ). Use anatomical left landmarks and normalized image coordinates, with y increasing downward. B is the vertex. Order is part of the model schema.

| Position | CSV name | A | B | C |
|---:|---|---|---|---|
| 1 | Shoulder_Angle | Hip | Shoulder | Elbow |
| 2 | Elbow_Angle | Shoulder | Elbow | Wrist |
| 3 | Hip_Angle | Shoulder | Hip | Knee |
| 4 | Knee_Angle | Hip | Knee | Ankle |
| 5 | Ankle_Angle | Knee | Ankle | (ankle.x, ankle.y + 0.1) |

The final feature describes shin orientation relative to the image vertical. Foot landmarks do not enter the formula. Independent scaling of x by image width and y by image height is inherited from the dataset. Aspect ratio can therefore affect these angles. Counting and form use a separate geometry path. [Schema and notebook provenance](../../feature_schema.md)
