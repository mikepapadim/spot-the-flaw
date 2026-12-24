package demo.flaw;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.nio.file.Path;
import java.util.SplittableRandom;

import javax.imageio.ImageIO;

import ai.beestream.jitnn.Backend;
import ai.beestream.jitnn.Grad;
import ai.beestream.jitnn.JitnnRuntime;
import ai.beestream.jitnn.Tensor;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.ObjectMapper;

/** Runs where the demo runs: on the GPU if there is one. Downloads the network if it is not there. */
class InspectorTest {

    private static Path model;

    @BeforeAll
    static void download() throws Exception {
        model = Model.download(part -> { });
    }

    private static byte[] picture(String name) throws IOException {
        try (var in = InspectorTest.class.getResourceAsStream("/META-INF/resources/parts/" + name)) {
            var image = ImageIO.read(in);
            var bytes = new byte[3 * Eye.WIDTH * Eye.HEIGHT];
            for (int i = 0; i < Eye.WIDTH * Eye.HEIGHT; i++) {
                int colour = image.getRGB(i % Eye.WIDTH, i / Eye.WIDTH);
                for (int c = 0; c < 3; c++) {
                    bytes[3 * i + c] = (byte) (colour >> 16 - 8 * c);
                }
            }
            return bytes;
        }
    }

    /** The parts of the demo itself: it may let a small flaw through, but not many, and it must find each kind of part. */
    @Test
    void itFindsTheFlawsOnTheBelt() throws IOException {
        JsonNode products;
        try (var in = InspectorTest.class.getResourceAsStream("/META-INF/resources/parts/parts.json")) {
            products = new ObjectMapper().readTree(in);
        }
        int right = 0;
        int all = 0;
        try (var eye = new Eye(model)) {
            for (var product : products) {
                var inspector = new Inspector();
                for (var good : product.get("good")) {
                    inspector.learn(eye, picture(good.asString()));
                }
                double strangeGood = 0;
                double strangeBad = 0;
                for (var part : product.get("line")) {
                    var verdict = inspector.inspect(eye, picture(part.asString()));
                    boolean bad = part.asString().contains("/bad-");
                    right += bad == verdict.score() > verdict.limit() ? 1 : 0;
                    all++;
                    strangeBad += bad ? verdict.score() / 6 : 0;
                    strangeGood += bad ? 0 : verdict.score() / 6;
                }
                System.out.printf("%s: good parts %.3f, bad parts %.3f%n", product.get("title").asString(), strangeGood, strangeBad);
                assertTrue(strangeBad > 1.25 * strangeGood, product.get("title").asString());
            }
        }
        System.out.printf("%d of %d parts are judged right%n", right, all);
        assertTrue(right >= 0.85 * all, right + " of " + all);
    }

    @Test
    void theGpuFindsTheSameNeighboursAsPlainJava() {
        var random = new SplittableRandom(1);
        int squares = 64;
        int remembered = 5 * squares;
        var seen = new float[squares * Eye.NUMBERS];
        var bank = new float[remembered * Eye.NUMBERS];
        for (int row = 0; row < remembered; row++) {
            direction(bank, row, random);
        }
        for (int square = 0; square < squares; square++) {
            if (square % 2 == 0) {
                System.arraycopy(bank, square * 4 * Eye.NUMBERS, seen, square * Eye.NUMBERS, Eye.NUMBERS); // known
            } else {
                direction(seen, square, random); // new
            }
        }
        for (int skip : new int[] {-1, 0, 2 * squares}) {
            float[][] here = nearest(seen, bank, squares, remembered, skip);
            float[][] plain = JitnnRuntime.with(Backend.REFERENCE, () -> nearest(seen, bank, squares, remembered, skip));
            assertArrayEquals(plain[0], here[0], 1e-5f);
            assertArrayEquals(plain[1], here[1]);
            for (int square = 0; square < squares && skip < 0; square += 2) {
                assertEquals(0, here[0][square], 1e-5f);
                assertEquals(4 * square, here[1][square]);
            }
        }
    }

    private static float[][] nearest(float[] seen, float[] bank, int squares, int remembered, int skip) {
        try (var scope = Grad.inferenceScope()) {
            var out = Memory.NEAREST.applyAll(null, null, Tensor.of(seen, squares, Eye.NUMBERS), Tensor.of(bank, remembered, Eye.NUMBERS), Tensor.of(new int[] {remembered, skip}, 2));
            JitnnRuntime.sync(Grad.keep(out[0]), Grad.keep(out[1]));
            return new float[][] {out[0].toFloatArray(), out[1].toFloatArray()};
        }
    }

    private static void direction(float[] rows, int row, SplittableRandom random) {
        double size = 0;
        for (int i = row * Eye.NUMBERS; i < (row + 1) * Eye.NUMBERS; i++) {
            rows[i] = (float) random.nextGaussian();
            size += rows[i] * rows[i];
        }
        for (int i = row * Eye.NUMBERS; i < (row + 1) * Eye.NUMBERS; i++) {
            rows[i] /= (float) Math.sqrt(size);
        }
    }
}
