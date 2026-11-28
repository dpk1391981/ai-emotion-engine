# aee-man.glb

The AI's 3D body: avatar **Male_Adult_08** from the Microsoft Rocketbox library
(<https://github.com/microsoft/Microsoft-Rocketbox>, MIT License, see `ROCKETBOX-LICENSE.md`).

Converted for the web by `scripts/avatar/rocketbox-to-glb.html`:
- FBX (`Export/Male_Adult_08_facial.fbx`) loaded with three.js, materials rebuilt as PBR
  (head 2048 px, body 1024 px JPEG; hair/eyelash cut-out as PNG),
- scaled to metres, bones renamed to standard names (Hips, Spine…, LeftArm, LeftHandIndex1…),
- face shapes kept: the 52 ARKit shapes (AK_01…AK_52 → browDownLeft…) and 15 visemes
  (AA_VI_* → viseme_aa…); the other 108 research shapes were dropped to keep the file small.

`npm run setup:mediapipe` (run by `./start.sh`) copies it to `public/avatars/`.

# aee-man-indian.glb (the default)

Avatar **Male_Adult_04** from the same Microsoft Rocketbox library (MIT), converted with
`scripts/avatar/rocketbox-to-glb.html?av=Male_Adult_04&tex=m006`. Its TGA textures are stored
bottom-up: flip them vertically when converting to JPG/PNG (head 2048 px, body 1024 px).
He wears his own clothes (leather jacket, hoodie, T-shirt), so the shirt recolour is off.

`aee-man-indian-ao-head.jpg` / `-body.jpg`: ambient occlusion baked from this model in
TextureCraft (`texturecraft-cli new … && texturecraft-cli bake … --maps ambientOcclusion`),
applied as `aoMap` (soft shadows in the eye sockets, nostrils, lips, ears, clothing folds).

The classic man is still available with `?man=classic`.

# aee-man-gentleman.glb (the default now)

Avatar **Male_Adult_15** (Rocketbox, MIT), a young man in a kurta-pajama, converted with
`rocketbox-to-glb.html?av=Male_Adult_15&tex=m204`. Texture edits before conversion (scripted with
PIL): the beard lightened to faint stubble and the skin made a little fairer, for a younger,
gentle look. `aee-man-gentleman-capmask.png` hides the model's cap (alphaMap) so his own hair
shows. AO maps baked in TextureCraft. In the app the white kurta is dyed (maroon by default;
`?kurta=peacock|saffron|emerald|royal|white|#hex`) with gold thread at the collar and placket.
`?man=casual` = the Indian man in the leather jacket, `?man=classic` = the first man.

# aee-man-young.glb (the default now)

**Business_Male_06** (Rocketbox Professions, MIT): a young, fit man with full, neat hair.
Converted with `rocketbox-to-glb.html?av=Business_Male_06&tex=m025`; texture edits: skin toned
to a fair wheatish Indian complexion, hair made jet black. His white shirt is dyed in the app
(maroon by default, `?shirt=peacock|saffron|emerald|royal|white|#hex`). AO baked in TextureCraft.
Teeth are placed from the face's own "upper lip up" shape, so they sit behind the lips on any model.
