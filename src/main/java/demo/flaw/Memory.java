package demo.flaw;

import java.util.Arrays;

import ai.beestream.jitnn.CustomOp;
import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.Shape;
import ai.beestream.jitnn.engine.Emitter;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.math.TornadoMath;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

/** What good parts look like: every square of every good part, 384 numbers each. This is all that is learned. */
final class Memory {

    static final int MOST = 24; // good parts
    private static final int TEAM = 128; // GPU threads that search together
    private static final int SHARE = 8; // squares that they search for, few enough for the fast memory of a Mac; Eye.SQUARES is a multiple of it

    private final float[] numbers = new float[MOST * Eye.SQUARES * Eye.NUMBERS];
    private float[] axes = new float[Eye.NUMBERS * 3];
    private int parts;
    private int version;

    // tag::memory[]
    /**
     * A TornadoVM kernel in plain Java. 128 GPU threads take 8 squares of the picture, go through everything that is remembered and
     * agree on the closest square for each. If even that one is far away, no good part ever looked like this.
     */
    static void nearest(KernelContext gpu, FloatArray seen, FloatArray bank, IntArray facts, FloatArray far, FloatArray like, int squares, int numbers) {
        float[] mine = gpu.allocateFloatLocalArray(SHARE * Eye.NUMBERS); // the 8 squares, in fast memory
        float[] best = gpu.allocateFloatLocalArray(SHARE * TEAM);
        int[] where = gpu.allocateIntLocalArray(SHARE * TEAM);
        int first = gpu.groupIdx * SHARE;
        int me = gpu.localIdx;
        for (int i = me; i < SHARE * numbers; i += TEAM) {
            mine[i] = seen.get(first * numbers + i);
        }
        for (int s = 0; s < SHARE; s++) {
            best[s * TEAM + me] = -1f;
            where[s * TEAM + me] = 0;
        }
        gpu.localBarrier();

        int remembered = facts.get(0);
        int skip = facts.get(1); // a good part does not count when it is compared with the others
        float[] same = new float[SHARE];
        for (int row = me; row < remembered; row += TEAM) {
            boolean own = skip >= 0 && row >= skip && row < skip + squares;
            if (!own) {
                for (int s = 0; s < SHARE; s++) {
                    same[s] = 0f;
                }
                for (int i = 0; i < numbers; i++) {
                    float known = bank.get(row * numbers + i); // read once, used 16 times
                    for (int s = 0; s < SHARE; s++) {
                        same[s] += mine[s * numbers + i] * known;
                    }
                }
                for (int s = 0; s < SHARE; s++) {
                    if (same[s] > best[s * TEAM + me]) {
                        best[s * TEAM + me] = same[s];
                        where[s * TEAM + me] = row;
                    }
                }
            }
        }

        for (int half = TEAM / 2; half > 0; half /= 2) { // a knockout tournament
            gpu.localBarrier();
            if (me < half) {
                for (int s = 0; s < SHARE; s++) {
                    int a = s * TEAM + me;
                    if (best[a + half] > best[a]) {
                        best[a] = best[a + half];
                        where[a] = where[a + half];
                    }
                }
            }
        }
        if (me == 0) {
            for (int s = 0; s < SHARE; s++) {
                far.set(first + s, TornadoMath.max(0f, 1f - best[s * TEAM]));
                like.set(first + s, where[s * TEAM]);
            }
        }
    }
    // end::memory[]

    /** The kernel as a jitNN operator, so that it runs in the same GPU plan as the network. */
    static final CustomOp NEAREST = CustomOp.builder("flaw.nearest")
            .inputs(DType.F32, DType.F32, DType.I32)
            .output((in, a) -> Shape.of(in[0].dim(0)), DType.F32)
            .output((in, a) -> Shape.of(in[0].dim(0)), DType.F32)
            .launch((e, n) -> {
                FloatArray seen = e.f32(n.in(0));
                FloatArray bank = e.f32(n.in(1));
                IntArray facts = e.i32(n.in(2));
                FloatArray far = e.f32(n.out(0));
                FloatArray like = e.f32(n.out(1));
                int squares = n.in(0).dim(0);
                int numbers = n.in(0).dim(1);
                e.task(Emitter.blocks1D(squares / SHARE, TEAM), (graph, id) -> graph.task(id, Memory::nearest, e.context(), seen, bank, facts, far, like, squares, numbers));
            })
            .reference(n -> {
                float[] seen = n.in(0).toFloatArray();
                float[] bank = n.in(1).toFloatArray();
                int[] facts = n.in(2).toIntArray();
                var far = (FloatArray) n.out(0).storage().host();
                var like = (FloatArray) n.out(1).storage().host();
                int squares = n.in(0).dim(0);
                int numbers = n.in(0).dim(1);
                for (int square = 0; square < squares; square++) {
                    float closest = -1;
                    int at = 0;
                    for (int row = 0; row < facts[0]; row++) {
                        if (facts[1] >= 0 && row >= facts[1] && row < facts[1] + squares) {
                            continue;
                        }
                        float same = 0;
                        for (int i = 0; i < numbers; i++) {
                            same += seen[square * numbers + i] * bank[row * numbers + i];
                        }
                        if (same > closest) {
                            closest = same;
                            at = row;
                        }
                    }
                    far.set(square, Math.max(0, 1 - closest));
                    like.set(square, at);
                }
            })
            .build();

    /** @return false if it is full */
    boolean add(float[] seen) {
        if (parts == MOST) {
            return false;
        }
        System.arraycopy(seen, 0, numbers, parts * seen.length, seen.length);
        parts++;
        version++;
        axes = Tints.axes(numbers, parts * Eye.SQUARES, axes);
        return true;
    }

    float[] part(int part) {
        int size = Eye.SQUARES * Eye.NUMBERS;
        return Arrays.copyOfRange(numbers, part * size, (part + 1) * size);
    }

    int parts() {
        return parts;
    }

    int squares() {
        return parts * Eye.SQUARES;
    }

    int version() {
        return version;
    }

    float[] numbers() {
        return numbers;
    }

    float[] axes() {
        return axes;
    }
}
