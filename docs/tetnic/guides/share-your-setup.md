# Share your setup: we want your pull request

**Pull requests go to the branch `tetnic`.** If git is not your tool, a post in the Discussions is just as good.

The tutorials here cover the cards and models we have run ourselves. There are many we have not. If you got a card
working, or a model running on a card nobody has tried, that is worth more to the next person than anything we
can guess.

**Open a pull request against this repository and add one file.** Copy the form below, fill in what you measured,
and leave out what you did not. **A pull request that says "this did not work, here is the error" is just as
welcome** — the failures are what save the next person a weekend.

You do not need to write well. You need to write what you ran and what came out.

## The form

Copy this into a new file named `<card>-<model>.md`, for example `rtx-3060-qwen-7b.md`.

```
# <the model> on <your card>

Tested on <date>, by <your name, if you like>.

**What you get.** Two sentences: the model, the card, the longest conversation you ran, and how fast it was for
one person and for several.

**What you need.** Card and its memory, computer memory, disk, driver version, operating system.

**Get the model.** The public name, the exact file, its size, and its licence.

**Start it.** One complete command that works. Say what each setting does when it is not obvious.

**Is it right?** One question to ask, and what a good answer looks like. Read the answer before you trust a speed.

**What we measured.** A table: date, the engine commit you built, how you measured. Numbers from a log, not from
memory.

**If it goes wrong.** The errors you really got, and what helped.

**What didn't work.** So nobody has to try it again.
```

## Three things that make a submission easy to publish

1. **Copy every number from a log or a table.** If you did not measure it, write "not measured". An estimate that
   looks like a measurement is the one thing that hurts.
2. **Say which commit you built.** Speeds move between versions, and a tutorial without a commit is a rumour.
3. **Read the answer, then trust the speed.** A fast model that says nonsense is not a result.

## What we do with it

We read it, and we test it if we have such a card. Most of these cards are not ours, so we cannot promise to run
yours. If we cannot reproduce it, we say so in the file and keep your numbers as yours. **Please do not put your machine's name, your address, your
paths, your keys or your tokens in the file.** A pull request is public.
