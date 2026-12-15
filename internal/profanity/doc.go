// Package profanity finds Russian obscene words in normalized text with a
// root dictionary. It does not normalize and does not make decisions.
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
