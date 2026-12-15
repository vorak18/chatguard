// Package deobfuscator turns chat text into the canonical form that the
// profanity dictionary and the toxicity model are trained on.
//
// # Data
//
// doubled.txt lists word fragments spelled with a doubled letter: Russian
// stems ("касс", "длинн", "программ") and English chat words ("class",
// "good"). The repeat stage collapses a run of three or more letters to two
// only when the doubled spelling contains one of these fragments, otherwise
// to one. The list was written by hand in this repository (commit d3b1ab2)
// from common chat vocabulary; it is not taken from a dataset or a
// third-party word list, so no external license applies. The homoglyph, leet
// and invisible-character tables are literals in homoglyph.go and fold.go
// and were written the same way.
//
// # Extending
//
// Add one lowercase fragment per line. A fragment must contain the doubled
// pair and be cut before the inflection so it covers all forms: "программ"
// covers "программа" and "программы". Then
//
//  1. add a case to a new or uncommitted file in testdata/golden showing the
//     collapse the fragment enables;
//  2. run the clean-corpus tests: no more than 1% of clean lines may change;
//  3. bump Version. Any change to a list changes Normalize output, and the
//     model and the benchmarks must be rebuilt on the new output.
package deobfuscator
