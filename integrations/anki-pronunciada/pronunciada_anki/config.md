**language**: the language of your cards when nothing in `languages` matches. One of `de en es fr it ja ko pt ru zh`.

**languages**: a language per deck or per note type, by name. A deck also covers its subdecks. Example: `{"Japanese": "ja", "Spanish::Sentences": "es"}`.

**field**: the name of the field that holds the sentence to read. Empty: the first field that has text.

**shortcut**: the key for "Check my pronunciation" during review.

**strictness**: 0 to 1. Higher marks more words as wrong. 0.5 is the default of Pronunciada.

**command**: the full path of the `pronunciada` program, if the add-on cannot find it by itself.

**server_url**: the address of a Pronunciada server you run yourself (`pronunciada serve`). Empty: the add-on starts one on this computer.
