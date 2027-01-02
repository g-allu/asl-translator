# Word list

`english.txt` has the 30,000 most frequent English words, most frequent first. `python -m ml.build_word_list` makes it from pinned downloads.

| Source | Used for | License |
| --- | --- | --- |
| [SymSpell](https://github.com/wolfgarbe/SymSpell) `frequency_dictionary_en_82_765.txt`, commit 91fe939, by Wolf Garbe | the words and their counts | MIT, see `LICENSE-SymSpell.txt` |
| [Google Books Ngram data](https://storage.googleapis.com/books/ngrams/books/datasetsv2.html), inside the SymSpell file | the counts | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| [SCOWL](http://wordlist.aspell.net/) by Kevin Atkinson, inside the SymSpell file | which words are English | permissive, see `LICENSE-SCOWL.txt` |

Changes: cut to 30,000 words without their counts. Words with other characters than a to z, and single letters other than "a" and "i", were left out. So were words on the [LDNOOBW list](https://github.com/LDNOOBW/List-of-Dirty-Naughty-Obscene-and-Otherwise-Bad-Words) (CC BY 4.0), which is not copied here.

`confusions.json` counts how the sequence model read each signed letter on validation clips (columns a to z, then missed; the row `extra` has letters that nobody signed). `scripts/evaluate_words.mjs` writes it.
