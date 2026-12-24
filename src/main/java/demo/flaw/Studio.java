package demo.flaw;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.function.Consumer;

import ai.beestream.jitnn.Backend;
import ai.beestream.jitnn.JitnnRuntime;
import io.quarkus.runtime.ShutdownEvent;
import io.quarkus.runtime.StartupEvent;
import jakarta.enterprise.context.ApplicationScoped;
import jakarta.enterprise.event.Observes;
import org.jboss.logging.Logger;

/** One thread that looks at the pictures of all pages, one after the other. */
@ApplicationScoped
public class Studio {

    private static final Logger LOG = Logger.getLogger("Eye");
    static final int HEAD = 8; // bytes before the colours: the number of the picture, and what to do with it
    static final int INSPECT = 0;
    static final int LEARN = 1;

    /** @param downloaded part of the network that is here, from 0 to 1 @param millis for one picture */
    public record Status(boolean ready, String problem, String device, double downloaded, double millis) {
    }

    private record Question(byte[] picture, Inspector inspector, Consumer<byte[]> answer) {
    }

    private final ArrayBlockingQueue<Question> questions = new ArrayBlockingQueue<>(64);
    private volatile Status status = new Status(false, "", "", 0, 0);
    private volatile long gpuMillis;
    private volatile boolean open = true;
    private Thread thread;

    void start(@Observes StartupEvent event) {
        thread = Thread.ofPlatform().name("eye").daemon().start(() -> {
            try {
                work();
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            } catch (Throwable e) { // TornadoVM reports a missing GPU as an Error
                LOG.error("the network has stopped", e);
                status = new Status(false, String.valueOf(e.getMessage()), "", 0, 0);
            }
        });
    }

    void stop(@Observes ShutdownEvent event) throws InterruptedException {
        open = false;
        if (thread != null) {
            thread.join(2000);
        }
    }

    private void work() throws Exception {
        var model = Model.download(part -> status = new Status(false, "", "", part, 0));
        status = new Status(false, "", "", 1, 0);
        long begin = System.nanoTime();
        try (var eye = new Eye(model)) {
            var nothing = new byte[3 * Eye.WIDTH * Eye.HEIGHT];
            var first = new Inspector(); // compiles everything for the GPU; later pictures replay it
            first.learn(eye, nothing);
            first.learn(eye, nothing);
            String device = JitnnRuntime.backend() != Backend.TORNADO ? "CPU, slowly: jitNN found no GPU" : JitnnRuntime.onMetal() ? "GPU (Metal)" : JitnnRuntime.onCuda() ? "GPU (CUDA)" : "GPU";
            gpuMillis = Start.millis();
            LOG.infof("the network is on the %s after %d ms", device, (System.nanoTime() - begin) / 1_000_000);
            status = new Status(true, "", device, 1, 0);
            double millis = 0;
            while (open) {
                var question = questions.poll(200, TimeUnit.MILLISECONDS);
                if (question == null) {
                    continue;
                }
                var picture = ByteBuffer.wrap(question.picture).order(ByteOrder.LITTLE_ENDIAN);
                int number = picture.getInt();
                boolean learn = picture.getInt() == LEARN;
                var colours = new byte[picture.remaining()];
                picture.get(colours);
                long start = System.nanoTime();
                var verdict = learn ? question.inspector.learn(eye, colours) : question.inspector.inspect(eye, colours);
                if (!learn) {
                    double took = (System.nanoTime() - start) / 1e6;
                    millis = millis == 0 || took > 10 * millis ? took : millis + 0.1 * (took - millis);
                }
                try {
                    question.answer.accept(answer(number, learn, verdict));
                } catch (RuntimeException e) { // that page has gone; the others stay
                    LOG.debug("nobody waits for this answer", e);
                }
                status = new Status(true, "", device, 1, millis);
            }
        }
    }

    /** Six numbers of four bytes, then for each square how strange it is, the good square that is closest, and its tint. */
    private static byte[] answer(int number, boolean learned, Inspector.Verdict verdict) {
        var answer = ByteBuffer.allocate(24 + Eye.SQUARES * 11).order(ByteOrder.LITTLE_ENDIAN);
        answer.putInt(number).putInt(learned ? LEARN : INSPECT).putFloat(verdict.score()).putFloat(verdict.limit()).putInt(verdict.parts()).putInt(0);
        for (float far : verdict.far()) {
            answer.putFloat(far);
        }
        for (float like : verdict.like()) {
            answer.putInt((int) like);
        }
        for (int c = 0; c < 3; c++) { // the three strongest differences between squares, as red, green and blue
            var sorted = new float[Eye.SQUARES];
            for (int i = 0; i < sorted.length; i++) {
                sorted[i] = verdict.tint()[3 * i + c];
            }
            java.util.Arrays.sort(sorted);
            float low = sorted[sorted.length / 50];
            float high = sorted[sorted.length - 1 - sorted.length / 50];
            for (int i = 0; i < sorted.length; i++) {
                answer.put(24 + 8 * Eye.SQUARES + 3 * i + c, (byte) Math.clamp((int) (255 * (verdict.tint()[3 * i + c] - low) / (high - low + 1e-6f)), 0, 255));
            }
        }
        return answer.array();
    }

    /** @return false if the picture was not taken: it has the wrong size, or too many are waiting */
    boolean ask(byte[] picture, Inspector inspector, Consumer<byte[]> answer) {
        return picture.length == HEAD + 3 * Eye.WIDTH * Eye.HEIGHT && questions.offer(new Question(picture, inspector, answer));
    }

    /** From the start of the JVM to the first result of the network; 0 until then. */
    long gpuMillis() {
        return gpuMillis;
    }

    Status status() {
        return status;
    }
}
