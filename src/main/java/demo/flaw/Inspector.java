package demo.flaw;

import java.util.Arrays;

/** Knows the good parts of one page and judges the next part. */
final class Inspector {

    /** @param score of the picture @param limit above it the part is bad; 0 as long as it is not known @param like for each square, the good square that is closest */
    record Verdict(float score, float limit, int parts, float[] far, float[] like, float[] tint) {
    }

    private final Memory memory = new Memory();
    private float limit;

    // tag::inspector[]
    /** Remembers a good part, then sets the limit: how unlike each other may good parts be? */
    Verdict learn(Eye eye, byte[] colours) {
        var look = eye.look(colours, memory);
        if (memory.add(look.seen()) && memory.parts() > 1) {
            var scores = new double[memory.parts()];
            for (int part = 0; part < scores.length; part++) {
                scores[part] = score(eye.compare(memory, part)); // each good part against all the others
            }
            double mean = Arrays.stream(scores).average().orElseThrow();
            double spread = Math.sqrt(Arrays.stream(scores).map(s -> (s - mean) * (s - mean)).sum() / (scores.length - 1));
            limit = (float) (mean + Math.max(STRICTNESS * spread, 0.1 * mean));
        }
        return verdict(look);
    }

    Verdict inspect(Eye eye, byte[] colours) {
        return verdict(eye.look(colours, memory));
    }

    /** A flaw is small, so only the strangest 1% of the squares count. */
    static float score(float[] far) {
        var sorted = far.clone();
        Arrays.sort(sorted);
        int most = Math.max(1, far.length / 100);
        float sum = 0;
        for (int i = sorted.length - most; i < sorted.length; i++) {
            sum += sorted[i];
        }
        return sum / most;
    }
    // end::inspector[]

    static final double STRICTNESS = 1.5;

    private Verdict verdict(Eye.Look look) {
        return new Verdict(memory.parts() == 0 ? 0 : score(look.far()), limit, memory.parts(), look.far(), look.like(), look.tint());
    }

}
