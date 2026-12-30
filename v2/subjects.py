"""Subjects, split BEFORE any request is written: test 100, dev 40, the rest train; the blog's 34 stand apart as `bridge`.

    python v2/subjects.py     writes v2/data/splits.json (deterministic) and prints the near-twins it kept on one side
"""
import hashlib
import json
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# Things that are nearly the same picture: a family never crosses a split. Members may be missing from the vocabulary.
FAMILIES = [x.split(", ") for x in """
fox, red fox|bear, polar bear, teddy bear|panda, red panda|moose, reindeer, elk, deer|llama, alpaca|camel, bison, water buffalo, highland cow, cow
horse, foal, zebra, unicorn, rocking horse, carousel horse, donkey|lion, lion cub, tiger|leopard, snow leopard, cheetah, lynx|cat, sleeping cat, black cat
dog, dachshund, corgi, poodle, border collie, wolf|rabbit, hare|mouse, hamster, guinea pig, chipmunk, squirrel, capybara|whale, orca, dolphin, narwhal, manatee
walrus, seal, sea lion|gorilla, orangutan, chimpanzee|goat, sheep, shepherd|wild boar, pig, piggy bank, tapir|owl, barn owl|eagle, falcon, griffin, phoenix
robin, blue jay, cardinal, goldfinch, sparrow, swallow|magpie, raven, crow|parrot, macaw, cockatoo, toucan|heron, crane, stork, flamingo, origami crane|swan, duck, duckling, goose
rooster, hen, chick, quail, pheasant|ostrich, emu|seagull, albatross, puffin, penguin|kingfisher, hummingbird|pigeon, dove|lizard, chameleon, iguana, gecko, newt|snake, cobra, eel, sea serpent
tortoise, sea turtle|frog, tree frog, toad|goldfish, koi carp, clownfish, angelfish, salmon, trout, fishbowl|shark, swordfish|octopus, squid|crab, lobster, shrimp, scorpion
scallop shell, conch shell, oyster, nautilus, snail|butterfly, monarch butterfly|bee, bumblebee, wasp|grasshopper, cricket, praying mantis|lotus flower, water lily|peony, dahlia, carnation, camellia, marigold
bluebell, snowdrop, hyacinth, foxglove|daisy, dandelion|tulip, crocus|cactus, aloe vera, succulent|maple leaf, oak leaf, ginkgo leaf, monstera leaf|willow tree, birch tree, oak tree, apple tree, tree stump, orchard, forest
magnolia branch, cherry blossom branch|mushroom, toadstool|apple, pear, peach, plum|orange, lemon, mandarin, grapefruit half|slice of watermelon, melon|raspberry, blackberry, blueberry, gooseberry, redcurrants
pumpkin, butternut squash, jack-o'-lantern|cabbage, lettuce, cauliflower, broccoli|turnip, beetroot, potato, onion|birthday cake, cupcake, slice of cake|ice cream cone, sundae|bowl of soup, bowl of rice, salad bowl, fruit bowl
cup of coffee, mug of cocoa, teacup, tea set, cup|jam jar, olive oil bottle, wine bottle|fork, spoon|frying pan, saucepan|pitcher, milk jug, vase|candle, candlestick|oil lamp, lantern, table lamp, street lamp, lighthouse lamp
mirror, hand mirror|clock, grandfather clock, alarm clock, pocket watch, wristwatch|armchair, rocking chair, stool, wooden chair, couch|table, desk|cradle, bed|basket, laundry basket, picnic basket, basket of eggs|bookshelf, open book, stack of books
mitten, glove|crown, tiara, king, queen, chess queen|sneaker, slipper, ballet slippers, leather boot, sandal|straw hat, beret, hat|backpack, handbag, purse, suitcase|eyeglasses, sunglasses|sweater, rain coat, jacket
guitar, banjo, mandolin, cello, violin, violinist|trumpet, saxophone, french horn, tuba|flute, clarinet|gramophone, vinyl record|drum, tambourine|toy train, steam locomotive, tram, train|doll, puppet|chess knight, chess queen
balloon, hot air balloon, child with a balloon, airship|roller skate, ice skate|bicycle, motorcycle, scooter, tricycle, cyclist|vintage car, taxi, pickup truck|bus, double-decker bus|tractor, bulldozer|caravan, camper van, covered wagon, horse carriage
sailboat, rowboat, canoe, kayak, fishing boat, tall ship, tugboat, paddle steamer, paper boat|biplane, airplane, helicopter|sled, sleigh|lighthouse, tower|windmill, watermill|cottage, log cabin, barn, church, stilt house|pagoda, temple
stone bridge, covered bridge|tent, tipi|bandstand, gazebo|mountain, volcano|lake, river, pond, swamp|island, beach, cliff|glacier, iceberg, snowy field|sunset over the sea, wave|full moon, starry sky|carousel, ferris wheel|garden gate, stone wall
witch, wizard|fairy, angel|dinosaur, stegosaurus, triceratops, dragon|woolly mammoth, elephant, rhinoceros|snowman, scarecrow in a field|sailor, pirate, fisherman|chef, baker|gardener, farmer|hammer, axe, saw, pliers, wrench, screwdriver
shovel, rake, garden trowel, garden shears|key, magnet|telescope, microscope, binoculars, magnifying glass|compass, sundial|spool of thread, ball of yarn, thimble, loom, sewing machine|wooden barrel, treasure chest|pencil, fountain pen, box of crayons, paintbrush
paint palette, easel|birdhouse, bird feeder, doghouse, bird cage swing|bow and arrow, bow tie|celery, leek, asparagus|bell pepper, chili pepper, tomato|sandwich, hot dog, taco, burrito, hamburger|loaf of bread, croissant|pie, waffle, doughnut, macaron, pizza
potted plant, geranium in a pot, seedling, bonsai tree|hedgehog, porcupine|candy cane, lollipop|fire truck, fire extinguisher|raccoon, badger, skunk|pine tree, palm tree, pinecone|beaver, otter, platypus|kiwi bird, kiwi half|fried egg, boiled egg|teapot, kettle
""".strip().replace("\n", "|").split("|")]  # fmt: skip


def categories():
    out = {}
    for line in (HERE / "data/vocabulary.txt").read_text().splitlines():
        if line and line[0] != "#":
            name, things = line.split(":", 1)
            out[name] = [x.strip() for x in things.split(",")]
    return out


def bridge():
    return sorted({json.loads(x)["thing"] for x in open(ROOT / "runs/final-test.jsonl")})


def version1_things():
    """The 297 extra names of version 1 (its training and its second test): all free for training now."""
    return {x.strip() for x in open(ROOT / "replicate/data/extra_things.txt") if x.strip()}


COMMON = set("a in of the on with bowl jar pair slice glass plate open old man bird tree plant half bottle box basket paper chess hot wooden sea".split())


def make(seed=2, dev=40, test=100):
    cats, held = categories(), set(bridge())
    where = {t: c for c, ts in cats.items() for t in ts}
    family = {}
    for f in FAMILIES:
        merged = set(f).union(*(family[t] for t in f if t in family))
        for t in merged:
            family[t] = merged
    near = {t for t in where if family.get(t, set()) & held}  # twins of the blog's things: train only, as version 1 did
    free = [t for t in where if t not in held and t not in near]
    rng = random.Random(seed)
    groups, seen = [], set()
    for t in free:
        if t not in seen:
            g = [x for x in free if x in family.get(t, {t})] if t in family else [t]
            seen.update(g)
            groups.append(g)
    rng.shuffle(groups)
    split = {"dev": [], "test": []}
    for name, want in (("test", test), ("dev", dev)):
        quota = {c: want * len(ts) / len(where) for c, ts in cats.items()}  # the same mix as the whole vocabulary
        for g in sorted(groups, key=len):
            c = where[g[0]]
            if len(split[name]) < want and quota[c] >= 0.5 and len(g) <= 3 and len(split[name]) + len(g) <= want:
                split[name] += g
                quota[c] -= len(g)
                groups.remove(g)
    for name, want in (("test", test), ("dev", dev)):  # rounding can leave a place free
        for g in [g for g in groups if len(g) == 1][: want - len(split[name])]:
            split[name] += g
            groups.remove(g)
    guarded = [x for t in split["dev"] + split["test"] for x in family.get(t, {t})]
    words = {w for t in guarded for w in re.findall(r"[a-z]+", t) if w not in COMMON}
    more = [t for t in sorted(version1_things()) if t not in where and t not in held and not words & set(re.findall(r"[a-z]+", t)) and not family.get(t, set()) & set(guarded)]
    split["train"] = sorted({t for g in groups for t in g} | near | set(more))
    split = {"train": split["train"], "dev": sorted(split["dev"]), "test": sorted(split["test"]), "bridge": sorted(held)}
    split["category"] = where
    return split


if __name__ == "__main__":
    s = make()
    (HERE / "data/splits.json").write_text(json.dumps(s, indent=0))
    import collections

    for k in ("train", "dev", "test", "bridge"):
        print(k, len(s[k]), dict(collections.Counter(s["category"].get(t, "-") for t in s[k])))
    print("dev:", ", ".join(s["dev"]))
    print("test:", ", ".join(s["test"]))
    sets = [set(s[k]) for k in ("train", "dev", "test", "bridge")]
    assert sum(map(len, sets)) == len(set().union(*sets))
