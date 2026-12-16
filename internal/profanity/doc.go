// Package profanity finds Russian obscene words in normalized text with a
// root dictionary. It does not normalize and does not make decisions.
//
// # Masks
//
// "*" and "#" between letters each hide exactly one letter. A run with masks
// is obscene when it has at least two letters, at most half of it is masked,
// and some filling passes the ordinary rule: prefixes, root, no exception.
// Masks at the edge of a run are dropped. When the run does not read as one
// obscene word, its letter parts are checked separately, because "*" also
// separates words.
//
// The masked corpora fix these decisions:
//   - "с*ка" and "с**а" are obscene although "сока" and "сова" also fit: a
//     writer who masks a letter of a harmless word has nothing to hide.
//   - "п*ривет", "пр*вет", "сп*сибо", "п*еда" are clean: no filling starts
//     with a root.
//   - "к*т", "д*м", "м*р" are clean: two letters around a mask spell no root.
//   - "х*у" is clean: it reads as a product, and no root fits it.
//   - "с*бе", "б*яха", "м*ндарин" are clean: the only root that fits spells an
//     excepted word.
//
// The price of the rule is that a short root can be hidden entirely: "на**ть"
// (начать), "по**л" (пошел), "с*бака" (собака), "ё*ик" (ёжик) read as "еб"
// or "ёб" and are reported. "мандар*н" is reported too, since its plain
// letters already hold a root and another filling avoids the exception. They
// are accepted to keep "за**ал" and "е*ать" found.
//
// Not found: more than half of a word masked ("х***й"); a masked word glued
// to the word before it by a separator ("привет*с*ка"); Latin look-alikes
// next to a mask, which Normalize leaves as they are ("x*й"); spelled-out
// letters that Normalize joins over a mask ("б*я*ь" arrives as "бяь").
//
// # Data
//
// roots.txt holds the beginnings of obscene words ("пизд", "еб", "бля") and
// of their irregular forms ("хуя", "сучк", "долбоёб"). exceptions.txt holds
// clean words that start with a root ("бляха", "мандарин", "себорея"). Both
// lists were written by hand in this repository (commit c00262b and later
// fixes); exceptions were added for false positives that the golden clean
// corpus exposed. No dataset or third-party word list was used, so no
// external license applies. OK.RU has no label for obscenity, so the lists
// are the only source of profanity detection.
//
// # Extending
//
// One lowercase entry per line. Normalize keeps ё, so a word written with
// both ё and е needs both spellings ("долбоёб", "долбоеб").
//
// A root matches at the start of a token after at most two prefixes are
// dropped; the shorter the root, the more clean words it hits. Before adding
// a root, put clean words that contain it into a new golden file under
// testdata/golden and check that Find stays silent on them.
//
// An exception is compared with the start of the whole token as written,
// before prefixes are dropped. Keep it as long as needed to name one clean
// word family: "себор" exempts "себорея", while "себ" would also exempt
// "себался", a common misspelling of "съебался".
//
// Dictionary changes alter cmd/deobf --profanity output, so the adversarial
// benchmark has to be rerun after them.
package profanity
