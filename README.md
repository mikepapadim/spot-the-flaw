# Spot the Flaw

Show it eight good parts. It has never seen a bad one, and finds them anyway: a missing component, a dent, a bite, and where it is.

It is all Java, in one process. The network is a vision transformer that somebody else trained on pictures of everything; here it runs in [jitNN](https://github.com/beestream-ai/jitNN), from its ONNX file. Nothing is trained for your part.
A [TornadoVM](https://github.com/beehive-lab/TornadoVM) kernel compares each piece of the picture with every piece of the good parts, and a [Quarkus](https://quarkus.io) server puts it on a page.

![Parts pass a scanner on a belt. Good ones get a green stamp, and flaws glow](media/spot-the-flaw.gif)

[The same as a video](media/spot-the-flaw.mp4)

## Run it

With [JBang](https://www.jbang.dev), without cloning anything:

```bash
jbang flaw@mikepapadim/spot-the-flaw
```

Or from a clone:

```bash
git clone https://github.com/mikepapadim/spot-the-flaw && cd spot-the-flaw
jbang flaw
```

Then open http://localhost:8096. The first start downloads the network, 89 MB, to `~/.cache/spot-the-flaw`. TornadoVM comes from Maven Central; there is no SDK to install.

You need Linux x86-64, an NVIDIA GPU and its driver, and the CUDA toolkit 12.6 or newer. JBang fetches JDK 25 if you do not have it.

**Mac:** the Metal driver for Apple silicon is included. Tested on a Mac with an M4 Pro, with JBang. [MAC_TESTING.md](MAC_TESTING.md) lists what is left to test.

`PORT` changes the port. The server listens on localhost only. What your camera sees stays on your computer.

### Start faster with Leyden

```bash
./run.sh
```

The first run builds the demo and records an [AOT cache](https://openjdk.org/jeps/514). Later runs start from that cache. It needs JDK 25 on the `PATH` or in `JAVA_HOME`. `./run.sh --plain` starts without the cache.

| Median of 5 starts, RTX 4090, JDK 25.0.2 | Without | With |
|---|---:|---:|
| The page answers | 0.60 s | 0.28 s |
| The network is on the GPU | 3.40 s | 2.48 s |

The kernels are still compiled for the GPU at each start; the cache does not cover them.

## Try

1. **Watch the belt.** Good and bad parts come in no order, and the program has seen none of them before.
2. **Choose another product.** It forgets everything, looks at eight good ones, and is ready.
3. **Press What it sees.** Pieces with the same colour look alike to the network. Nobody told it what a pin or a capsule is.
4. **Move Strictness.** Stricter finds more flaws and rejects more good parts. That is a decision for people, not for the network.
5. **Press Camera.** Put something on the table, show it from a few sides as good, then break it, scratch it, or put a coin on it.
6. **Show the code.**

## How it works

```
picture ─> 616 x 448 dots ─> network (jitNN) ─> 1,408 descriptions ─> search (TornadoVM) ─> how far is the closest good piece? ─> heat
```

1. **The network** is [DINOv2 Small](https://huggingface.co/facebook/dinov2-small): 22 million weights. It describes each piece of 14 x 14 dots with 384 numbers, so that pieces that look alike get numbers that are alike.
2. **Learning is remembering.** The descriptions of the good parts stay on the GPU. That is all; the idea is from [PatchCore](https://arxiv.org/abs/2106.08265) and [AnomalyDINO](https://arxiv.org/abs/2405.14529).
3. **The kernel** in [`Memory`](src/main/java/demo/flaw/Memory.java) compares each of the 1,408 pieces of a new picture with all pieces of the good parts: 16 million comparisons of 384 numbers for eight parts.
4. **The limit sets itself.** [`Inspector`](src/main/java/demo/flaw/Inspector.java) compares each good part with the other good ones. A new part may differ a little more than they do.

## How good is it?

Eight good parts, then 161 pictures that it has not seen, 61 good and 100 bad, for each product. The area under the ROC curve is 1 for a perfect order and 0.5 for guessing.

| Product | Area under the ROC curve | Good parts that pass | Flaws found |
|---|---:|---:|---:|
| Distance sensor | 0.961 | 95% | 74% |
| Charger board | 0.985 | 96% | 90% |
| Cashew | 0.963 | 88% | 91% |
| Capsules | 0.948 | 100% | 32% |
| Chewing gum | 0.985 | 90% | 96% |

The last two columns are for the strictness that the page starts with. Capsules show what one number hides: the order is good, but eight pictures of loose capsules differ so much that the limit is too generous. Move **Strictness** there.
These are five of the seven products that were tried. Macaroni, with 0.819, was the worst and is not on the page.

## Tests

`./mvnw package` runs them. They need the network, and download it if it is not there. One compares the kernel with plain Java; the other judges all parts on the belts.

## Pictures and license

- The parts: [VisA](https://github.com/amazon-science/spot-diff), © Amazon, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), cropped and made smaller.
- The network: Apache License 2.0, in the [ONNX version of the onnx-community](https://huggingface.co/onnx-community/dinov2-small). It is downloaded, not part of this repository.
- The code: [Apache License 2.0](LICENSE).

See also [Hologram](https://github.com/mikepapadim/hologram): your webcam in 3D, with a network of the same family.
