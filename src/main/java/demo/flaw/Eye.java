package demo.flaw;

import java.io.IOException;
import java.nio.file.Path;
import java.util.Map;

import ai.beestream.jitnn.F;
import ai.beestream.jitnn.Grad;
import ai.beestream.jitnn.JitnnRuntime;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.onnx.OnnxModel;
import ai.beestream.jitnn.onnx.OnnxSession;

/** Looks at a picture and compares it with the good parts. Belongs to one thread: jitNN records what a thread computes. */
final class Eye implements AutoCloseable {

    static final int ACROSS = 44; // squares of 14 x 14 dots
    static final int DOWN = 32;
    static final int SQUARES = ACROSS * DOWN;
    static final int WIDTH = ACROSS * Model.PATCH;
    static final int HEIGHT = DOWN * Model.PATCH;
    static final int NUMBERS = 384; // what the network says about each square
    private static final float[] MEAN = {0.485f, 0.456f, 0.406f}; // of the pictures that the network learned from
    private static final float[] SPREAD = {0.229f, 0.224f, 0.225f};

    /** @param seen 384 numbers for each square @param far how unlike anything good each square is, from 0 to 1 @param like the good square that is closest
     *  @param tint three numbers for each square: the same tint is the same kind of thing */
    record Look(float[] seen, float[] far, float[] like, float[] tint) {
    }

    private final OnnxSession network;
    private final Tensor bank = Tensor.persistent(Tensor.zeros(Memory.MOST * SQUARES, NUMBERS)); // stays on the GPU
    private final Tensor axes = Tensor.persistent(Tensor.zeros(NUMBERS, 3));
    private Memory loaded;
    private int version = -1;

    Eye(Path model) throws IOException {
        network = OnnxSession.of(Model.fit(OnnxModel.load(model), WIDTH, HEIGHT), true);
    }

    // tag::eye[]
    /** From dots to a verdict for every square, as one GPU plan. The network has never seen a part like this, or a flaw. */
    Look look(byte[] colours, Memory memory) {
        load(memory);
        try (var scope = Grad.inferenceScope()) {
            Tensor picture = Tensor.of(planes(colours), 1, 3, HEIGHT, WIDTH);
            Tensor words = network.run(Map.of("pixel_values", picture)).get("last_hidden_state");
            Tensor seen = Grad.keep(F.lpNormalize(words.narrow(1, 1, SQUARES).reshape(SQUARES, NUMBERS), 2, 1, 1e-6f));
            Tensor[] nearest = Memory.NEAREST.applyAll(null, null, seen, bank, Tensor.of(new int[] {memory.squares(), -1}, 2));
            Tensor far = Grad.keep(nearest[0]);
            Tensor like = Grad.keep(nearest[1]);
            Tensor tint = Grad.keep(seen.matmul(axes));
            JitnnRuntime.sync(seen, far, like, tint); // now it all runs
            return new Look(seen.toFloatArray(), far.toFloatArray(), like.toFloatArray(), tint.toFloatArray());
        }
    }
    // end::eye[]

    /** How unlike the other good parts one of them is. */
    float[] compare(Memory memory, int part) {
        load(memory);
        return Grad.inference(() -> Memory.NEAREST.applyAll(null, null, Tensor.of(memory.part(part), SQUARES, NUMBERS), bank,
                Tensor.of(new int[] {memory.squares(), part * SQUARES}, 2))[0]).toFloatArray();
    }

    private void load(Memory memory) {
        if (loaded != memory || version != memory.version()) {
            bank.copyFrom(memory.numbers());
            axes.copyFrom(memory.axes());
            loaded = memory;
            version = memory.version();
        }
    }

    private static float[] planes(byte[] colours) {
        int dots = WIDTH * HEIGHT;
        var planes = new float[3 * dots];
        for (int i = 0; i < dots; i++) {
            for (int c = 0; c < 3; c++) {
                planes[c * dots + i] = ((colours[3 * i + c] & 255) / 255f - MEAN[c]) / SPREAD[c];
            }
        }
        return planes;
    }

    @Override
    public void close() {
        network.close();
    }
}
