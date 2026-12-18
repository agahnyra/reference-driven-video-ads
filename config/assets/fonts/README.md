# Fonts

Open-licence fonts for on-screen text, CTA buttons, end cards and subtitles (`config/settings/text_styles.json`,
`config/settings/end_cards.json`, `config/settings/audio.json`). Each licence file sits next to its fonts.

| File | Family | Licence |
|---|---|---|
| Montserrat-SemiBold.ttf, Montserrat-Bold.ttf, Montserrat-ExtraBold.ttf, Montserrat-Black.ttf | Montserrat | SIL Open Font License 1.1 (`OFL-Montserrat.txt`) |
| Anton-Regular.ttf | Anton | SIL Open Font License 1.1 (`OFL-Anton.txt`) |
| BebasNeue-Regular.ttf | Bebas Neue | SIL Open Font License 1.1 (`OFL-BebasNeue.txt`) |
| Poppins-Bold.ttf, Poppins-ExtraBold.ttf | Poppins | SIL Open Font License 1.1 (`OFL-Poppins.txt`) |
| ArchivoBlack-Regular.ttf | Archivo Black | SIL Open Font License 1.1 (`OFL-ArchivoBlack.txt`) |
| Bangers-Regular.ttf | Bangers | SIL Open Font License 1.1 (`OFL-Bangers.txt`) |
| PermanentMarker-Regular.ttf | Permanent Marker | Apache License 2.0 (`LICENSE-PermanentMarker.txt`) |
| Cinzel[wght].ttf | Cinzel, variable weight 400–900 | SIL Open Font License 1.1 (`OFL-Cinzel.txt`) |

Permanent Marker has no Turkish letters (ş, ğ, İ); Bebas Neue, Bangers and Poppins have no arrow glyphs. Text that
needs a missing glyph is drawn in `text_styles.json → placement.fallback_font`, and the edit report marks it
(`font_fallback`).
