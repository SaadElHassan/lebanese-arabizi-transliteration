# Zero-shot prompt

The captured predictions use the following task instruction with a CSV containing IDs and Arabizi inputs. The references were omitted.

> Your task is to perform word-level Lebanese Arabizi-to-Arabic transliteration.
>
> Arabizi is Arabic written using Latin characters and numbers.
>
> The attached CSV file contains an identifier (id) and a Lebanese Arabizi input (arabizi) for each row.
>
> Instructions:
>
> - Transliterate each input into Arabic script while preserving its original Lebanese dialectal wording.
> - Do not translate into Modern Standard Arabic.
> - Treat each input independently, without assuming surrounding sentence context.
> - Provide exactly one Arabic-script prediction per input, choosing the most plausible reading.
> - Do not provide alternative spellings, explanations, or translations.
> - Do not use external dictionaries, web searches, or programmatic transliteration rules.
> - Preserve every identifier and the original row order.
>
> Return a complete CSV file with exactly these two columns:
>
> `id,prediction`
>
> Process every row in the attached file without skipping any entries.
