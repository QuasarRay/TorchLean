/*
 * TorchLean's device tracer for CUDA, on CUPTI's activity API: it records the kernels, copies and
 * memsets that ran on the devices of the process, the host synchronizations, and the graph
 * launches, each with the host thread and the host time of the CUDA call that queued it. The
 * profiler (TorchLean/NN/Profiler/Activity.lean) gives each record to the innermost span of that
 * thread around that time.
 *
 * It is a shared library of its own (`torchlean_cupti` in the lakefile), never linked into a
 * TorchLean executable: the profiler loads it (csrc/cupti/loader.c) only when a capture asks for
 * kernels, so a run without it never touches CUPTI. Any process can load it the same way, which is
 * how scripts/bench/profiler_torch.py traces a PyTorch program, or inject it into a CUDA program
 * with CUDA_INJECTION64_PATH, which records the whole process into the file named by
 * TORCHLEAN_TRACE_OUT (default torchlean-trace.tsv) at exit. It listens on nothing and writes at
 * most that one file.
 *
 * Exports:
 *   int torchlean_trace_start(void)
 *       start recording: 0 on success, else a CUPTI error, explained by torchlean_trace_error
 *   char *torchlean_trace_take(size_t *length)
 *       the records since the start or the last take, as text (below), in a buffer that the
 *       caller frees with torchlean_trace_free
 *   void torchlean_trace_free(char *)
 *   void torchlean_trace_stop(void)
 *       stop recording and drop what was not taken
 *   const char *torchlean_trace_error(void)
 *       the reason of the last failure
 *   const char *torchlean_trace_name(void)
 *       "cupti" and CUPTI's version
 *
 * The text: a first line `#torchlean-trace-1<TAB>NAME<TAB>dropped=N` (N records CUPTI dropped
 * since the last take), then one line per record with twelve fields separated by tabs:
 *   kind device stream start end bytes detail graph thread issued family name
 * kind is K (a kernel), C (a copy), S (a memset), Y (a synchronization) or G (a graph launch);
 * start and end are on CLOCK_MONOTONIC in nanoseconds, the clock of Lean's IO.monoNanosNow, for
 * device work as CUPTI converts the device's own times; detail is a copy's direction (h2d, d2h,
 * d2d, h2h) or a synchronization's type (event, stream, context, wait), else `-`; graph is the
 * graph a record ran in, 0 for none; thread and issued are the system thread id (gettid, Lean's
 * IO.getTID) and the start of the CUDA call that queued the record, 0 when CUPTI gave none; family
 * is a kernel's family (kernelFamily below), else `-`; name is a kernel's demangled name without
 * its parameters, or a graph launch's call, else `-`. It grew out of an injection tool that wrote
 * the kernels, copies and memsets of a process into a file at exit; the calls, synchronizations,
 * graphs, the correlation and the in-process start and take are new.
 */
#include <cupti.h>

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__GNUC__) || defined(__clang__)
#define TRACE_EXPORT __attribute__((visibility("default")))
#else
#define TRACE_EXPORT
#endif

/* libstdc++'s demangler (the C++ ABI); the library links libstdc++. */
char *__cxa_demangle(const char *mangled, char *out, size_t *length, int *status);

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static char error[512];
static char tracerName[64];
static int registered;
static int recording;
static uint64_t dropped;

#define BUFFER_BYTES (8u << 20)

static const CUpti_ActivityKind kinds[] = {
  CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL, CUPTI_ACTIVITY_KIND_MEMCPY, CUPTI_ACTIVITY_KIND_MEMSET,
  CUPTI_ACTIVITY_KIND_RUNTIME, CUPTI_ACTIVITY_KIND_DRIVER, CUPTI_ACTIVITY_KIND_SYNCHRONIZATION,
};
#define KIND_COUNT (sizeof kinds / sizeof kinds[0])

/* ## Kernel names and families */

/* A kernel name as the records show it: demangled, without a leading `void ` and without its
   parameter list, and its family. */
typedef struct {
  char *mangled;
  char *shown;
  const char *family;
} Name;

static Name *names;
static size_t nameCount, nameCapacity;

/* The family of a kernel by the first pattern its demangled name contains, in this order: the
   kernels TorchLean generates, then the libraries' matrix products and convolutions, then ATen's
   kernel templates. A table of name patterns for CUDA's libraries; another device's tracer names
   its own families. */
static const struct { const char *pattern; const char *family; } families[] = {
  {"torchlean_kernel", "generated"},
  {"gemm", "matmul"}, {"Gemm", "matmul"}, {"gemv", "matmul"}, {"cutlass", "matmul"},
  {"xmma", "matmul"}, {"cublas", "matmul"}, {"splitK", "matmul"}, {"dot_kernel", "matmul"},
  {"implicit_convolve", "conv"}, {"winograd", "conv"}, {"wgrad", "conv"}, {"dgrad", "conv"},
  {"conv", "conv"}, {"Conv", "conv"}, {"cudnn", "conv"}, {"fft", "fft"},
  {"pool", "pool"}, {"Pool", "pool"},
  {"softmax", "softmax"}, {"Softmax", "softmax"},
  {"norm", "norm"}, {"Norm", "norm"},
  {"reduce", "reduce"}, {"Reduce", "reduce"}, {"ArgMax", "reduce"}, {"ArgMin", "reduce"},
  {"scatter", "index"}, {"gather", "index"}, {"index", "index"}, {"Index", "index"},
  {"embedding", "index"}, {"CatArray", "index"}, {"cat_", "index"},
  {"sort", "sort"}, {"radix", "sort"}, {"topk", "sort"},
  {"curand", "random"}, {"philox", "random"}, {"distribution", "random"},
  {"Fill", "fill"}, {"fill", "fill"},
  {"copy", "copy"}, {"Copy", "copy"},
  {"elementwise", "elementwise"}, {"Functor", "elementwise"}, {"pointwise", "elementwise"},
};

static const char *kernelFamily(const char *shown) {
  for (size_t i = 0; i < sizeof families / sizeof families[0]; i++)
    if (strstr(shown, families[i].pattern)) return families[i].family;
  return "other";
}

/* `text` with tabs and line breaks as spaces, a leading `void ` and a final parameter list cut. */
static char *shownName(const char *text) {
  if (strncmp(text, "void ", 5) == 0) text += 5;
  size_t n = strlen(text);
  if (n > 0 && text[n - 1] == ')') {
    int depth = 0;
    for (size_t i = n; i-- > 0;) {
      if (text[i] == ')') depth++;
      else if (text[i] == '(' && --depth == 0) { n = i; break; }
    }
  }
  char *out = malloc(n + 1);
  if (!out) return NULL;
  for (size_t i = 0; i < n; i++) out[i] = (text[i] == '\t' || text[i] == '\n') ? ' ' : text[i];
  out[n] = 0;
  return out;
}

/* The index of kernel `mangled` among `names`, added on first sight; -1 when memory runs out.
   Called with the lock held. A program has a few hundred kernels, so a linear search is cheap
   next to the record itself. */
static long nameOf(const char *mangled) {
  if (!mangled) mangled = "?";
  for (size_t i = 0; i < nameCount; i++)
    if (strcmp(names[i].mangled, mangled) == 0) return (long)i;
  if (nameCount == nameCapacity) {
    size_t capacity = nameCapacity ? 2 * nameCapacity : 64;
    Name *grown = realloc(names, capacity * sizeof *grown);
    if (!grown) return -1;
    names = grown;
    nameCapacity = capacity;
  }
  int status = 0;
  char *demangled = __cxa_demangle(mangled, NULL, NULL, &status);
  char *shown = shownName(status == 0 && demangled ? demangled : mangled);
  free(demangled);
  char *copy = strdup(mangled);
  if (!shown || !copy) { free(shown); free(copy); return -1; }
  names[nameCount] = (Name){copy, shown, kernelFamily(shown)};
  return (long)nameCount++;
}

/* ## Calls, by correlation id */

/* The CUDA call with a correlation id: its thread and start, and whether it launched a graph. */
typedef struct {
  uint32_t correlation;
  uint32_t thread;
  uint64_t start;
} Call;

static Call *calls;
static size_t callCount, callCapacity; /* an open-addressing table; capacity a power of two */

static int insertCall(Call c);

static int growCalls(void) {
  size_t capacity = callCapacity ? 2 * callCapacity : 4096;
  Call *old = calls;
  size_t oldCapacity = callCapacity;
  calls = calloc(capacity, sizeof *calls);
  if (!calls) { calls = old; return 0; }
  callCapacity = capacity;
  callCount = 0;
  for (size_t i = 0; i < oldCapacity; i++)
    if (old[i].correlation) insertCall(old[i]);
  free(old);
  return 1;
}

static int insertCall(Call c) {
  if (c.correlation == 0) return 1;
  if (2 * (callCount + 1) > callCapacity && !growCalls()) return 0;
  size_t mask = callCapacity - 1;
  for (size_t i = (c.correlation * 2654435761u) & mask;; i = (i + 1) & mask) {
    if (calls[i].correlation == 0) { calls[i] = c; callCount++; return 1; }
    if (calls[i].correlation == c.correlation) { calls[i] = c; return 1; }
  }
}

static const Call *findCall(uint32_t correlation) {
  if (correlation == 0 || callCapacity == 0) return NULL;
  size_t mask = callCapacity - 1;
  for (size_t i = (correlation * 2654435761u) & mask;; i = (i + 1) & mask) {
    if (calls[i].correlation == 0) return NULL;
    if (calls[i].correlation == correlation) return &calls[i];
  }
}

/* ## Records */

typedef struct {
  char kind;           /* K, C, S, Y or G */
  const char *detail;  /* a copy's direction or a synchronization's type */
  uint32_t device, stream, graph;
  uint32_t correlation, fallback;  /* the call that queued it, and a second id to try */
  uint64_t start, end, bytes;
  long name;           /* a kernel's, as its index among `names` */
  const char *call;    /* a graph launch's */
  uint32_t thread;     /* known already for a graph launch */
} Record;

static Record *records;
static size_t recordCount, recordCapacity;

static void pushRecord(Record r) {
  if (recordCount == recordCapacity) {
    size_t capacity = recordCapacity ? 2 * recordCapacity : 4096;
    Record *grown = realloc(records, capacity * sizeof *grown);
    if (!grown) { dropped++; return; }
    records = grown;
    recordCapacity = capacity;
  }
  records[recordCount++] = r;
}

static const char *direction(uint8_t copyKind) {
  switch (copyKind) {
  case CUPTI_ACTIVITY_MEMCPY_KIND_HTOD: case CUPTI_ACTIVITY_MEMCPY_KIND_HTOA: return "h2d";
  case CUPTI_ACTIVITY_MEMCPY_KIND_DTOH: case CUPTI_ACTIVITY_MEMCPY_KIND_ATOH: return "d2h";
  case CUPTI_ACTIVITY_MEMCPY_KIND_HTOH: return "h2h";
  default: return "d2d";
  }
}

static const char *syncType(CUpti_ActivitySynchronizationType type) {
  switch (type) {
  case CUPTI_ACTIVITY_SYNCHRONIZATION_TYPE_EVENT_SYNCHRONIZE: return "event";
  case CUPTI_ACTIVITY_SYNCHRONIZATION_TYPE_STREAM_SYNCHRONIZE: return "stream";
  case CUPTI_ACTIVITY_SYNCHRONIZATION_TYPE_CONTEXT_SYNCHRONIZE: return "context";
  default: return "wait";
  }
}

/* Whether the call `cbid` of `domain` launches a graph; the names are read once per id. */
static int launchesGraph(CUpti_CallbackDomain domain, CUpti_CallbackId cbid, const char **call) {
  static signed char known[2][4096];
  int d = domain == CUPTI_CB_DOMAIN_RUNTIME_API ? 0 : 1;
  const char *text = NULL;
  if (cbid < 4096 && known[d][cbid] < 0) return 0;
  if (cuptiGetCallbackName(domain, cbid, &text) != CUPTI_SUCCESS || !text) text = "";
  int graph = strncmp(text, "cudaGraphLaunch", 15) == 0 || strncmp(text, "cuGraphLaunch", 13) == 0;
  if (cbid < 4096) known[d][cbid] = graph ? 1 : -1;
  *call = text;
  return graph;
}

/* ## CUPTI's buffers */

static void CUPTIAPI request(uint8_t **buffer, size_t *size, size_t *maxRecords) {
  *buffer = aligned_alloc(8, BUFFER_BYTES);
  *size = *buffer ? BUFFER_BYTES : 0;
  *maxRecords = 0;
}

static void CUPTIAPI complete(CUcontext context, uint32_t streamId, uint8_t *buffer, size_t size,
                              size_t valid) {
  (void)size;
  CUpti_Activity *r = NULL;
  pthread_mutex_lock(&lock);
  while (recording && cuptiActivityGetNextRecord(buffer, valid, &r) == CUPTI_SUCCESS) {
    switch (r->kind) {
    case CUPTI_ACTIVITY_KIND_KERNEL:
    case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL: {
      CUpti_ActivityKernel10 *k = (CUpti_ActivityKernel10 *)r;
      long n = nameOf(k->name);
      if (n < 0) { dropped++; break; }
      pushRecord((Record){.kind = 'K', .device = k->deviceId, .stream = k->streamId,
                          .graph = k->graphId, .correlation = k->correlationId,
                          .start = k->start, .end = k->end, .name = n});
      break;
    }
    case CUPTI_ACTIVITY_KIND_MEMCPY: {
      CUpti_ActivityMemcpy6 *m = (CUpti_ActivityMemcpy6 *)r;
      pushRecord((Record){.kind = 'C', .detail = direction(m->copyKind), .device = m->deviceId,
                          .stream = m->streamId, .graph = m->graphId,
                          .correlation = m->correlationId, .fallback = m->runtimeCorrelationId,
                          .start = m->start, .end = m->end, .bytes = m->bytes});
      break;
    }
    case CUPTI_ACTIVITY_KIND_MEMSET: {
      CUpti_ActivityMemset4 *m = (CUpti_ActivityMemset4 *)r;
      pushRecord((Record){.kind = 'S', .device = m->deviceId, .stream = m->streamId,
                          .graph = m->graphId, .correlation = m->correlationId,
                          .start = m->start, .end = m->end, .bytes = m->bytes});
      break;
    }
    case CUPTI_ACTIVITY_KIND_SYNCHRONIZATION: {
      CUpti_ActivitySynchronization2 *y = (CUpti_ActivitySynchronization2 *)r;
      pushRecord((Record){.kind = 'Y', .detail = syncType(y->type), .stream = y->streamId,
                          .correlation = y->correlationId, .start = y->start, .end = y->end});
      break;
    }
    case CUPTI_ACTIVITY_KIND_RUNTIME:
    case CUPTI_ACTIVITY_KIND_DRIVER: {
      CUpti_ActivityAPI *a = (CUpti_ActivityAPI *)r;
      if (!insertCall((Call){a->correlationId, a->threadId, a->start})) dropped++;
      const char *call = NULL;
      CUpti_CallbackDomain domain = r->kind == CUPTI_ACTIVITY_KIND_RUNTIME
                                        ? CUPTI_CB_DOMAIN_RUNTIME_API : CUPTI_CB_DOMAIN_DRIVER_API;
      if (launchesGraph(domain, a->cbid, &call))
        pushRecord((Record){.kind = 'G', .correlation = a->correlationId, .start = a->start,
                            .end = a->end, .call = call, .thread = a->threadId});
      break;
    }
    default:
      break;
    }
  }
  size_t lost = 0;
  if (cuptiActivityGetNumDroppedRecords(context, streamId, &lost) == CUPTI_SUCCESS)
    dropped += lost;
  pthread_mutex_unlock(&lock);
  free(buffer);
}

/* CLOCK_MONOTONIC in nanoseconds: the clock of every record, and of Lean's IO.monoNanosNow. */
static uint64_t CUPTIAPI monotonic(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

static int fail(const char *what, CUptiResult result) {
  const char *text = NULL;
  if (cuptiGetResultString(result, &text) != CUPTI_SUCCESS || !text) text = "unknown error";
  snprintf(error, sizeof error, "%s: %s", what, text);
  return (int)result ? (int)result : -1;
}

static void disableAll(void) {
  for (size_t i = 0; i < KIND_COUNT; i++) cuptiActivityDisable(kinds[i]);
}

/* ## The exports */

TRACE_EXPORT const char *torchlean_trace_error(void) { return error; }

TRACE_EXPORT const char *torchlean_trace_name(void) {
  if (!tracerName[0]) {
    uint32_t version = 0;
    if (cuptiGetVersion(&version) == CUPTI_SUCCESS)
      snprintf(tracerName, sizeof tracerName, "cupti %u", version);
    else
      snprintf(tracerName, sizeof tracerName, "cupti");
  }
  return tracerName;
}

TRACE_EXPORT int torchlean_trace_start(void) {
  CUptiResult result;
  pthread_mutex_lock(&lock);
  int code = 0;
  if (!registered) {
    /* Thread ids as gettid gives them, the ids of IO.getTID, and every time on one clock; both
       before any kind is enabled. */
    if ((result = cuptiSetThreadIdType(CUPTI_ACTIVITY_THREAD_ID_TYPE_SYSTEM)) != CUPTI_SUCCESS)
      code = fail("cuptiSetThreadIdType", result);
    else if ((result = cuptiActivityRegisterTimestampCallback(monotonic)) != CUPTI_SUCCESS)
      code = fail("cuptiActivityRegisterTimestampCallback", result);
    else if ((result = cuptiActivityRegisterCallbacks(request, complete)) != CUPTI_SUCCESS)
      code = fail("cuptiActivityRegisterCallbacks", result);
    else
      registered = 1;
  }
  if (code == 0) {
    recording = 1;
    for (size_t i = 0; i < KIND_COUNT && code == 0; i++)
      if ((result = cuptiActivityEnable(kinds[i])) != CUPTI_SUCCESS)
        code = fail("cuptiActivityEnable", result);
    if (code != 0) {
      recording = 0;
      disableAll();
    }
  }
  pthread_mutex_unlock(&lock);
  return code;
}

/* The text of one record, with its call looked up. */
static int formatRecord(char *out, size_t room, const Record *r) {
  const Call *c = findCall(r->correlation);
  if (!c) c = findCall(r->fallback);
  uint64_t thread = r->kind == 'G' ? r->thread : (c ? c->thread : 0);
  uint64_t issued = r->kind == 'G' ? r->start : (c ? c->start : 0);
  const char *family = r->kind == 'K' ? names[r->name].family : "-";
  const char *shown = r->kind == 'K' ? names[r->name].shown : (r->kind == 'G' ? r->call : "-");
  return snprintf(out, room, "%c\t%u\t%u\t%llu\t%llu\t%llu\t%s\t%u\t%llu\t%llu\t%s\t%s\n", r->kind,
                  r->device, r->stream, (unsigned long long)r->start, (unsigned long long)r->end,
                  (unsigned long long)r->bytes, r->detail ? r->detail : "-", r->graph,
                  (unsigned long long)thread, (unsigned long long)issued, family,
                  shown && shown[0] ? shown : "-");
}

TRACE_EXPORT char *torchlean_trace_take(size_t *length) {
  /* Every buffer CUPTI holds, the records of work still running excepted, comes back through
     `complete` before this returns. */
  cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
  pthread_mutex_lock(&lock);
  size_t room = 128;
  for (size_t i = 0; i < recordCount; i++) {
    const Record *r = &records[i];
    const char *shown = r->kind == 'K' ? names[r->name].shown : (r->kind == 'G' ? r->call : "-");
    /* Eleven numbers and words of at most 20 characters each, twelve separators. */
    room += 256 + (shown ? strlen(shown) : 1);
  }
  char *out = malloc(room);
  size_t used = 0;
  if (out) {
    used += snprintf(out, room, "#torchlean-trace-1\t%s\tdropped=%llu\n", torchlean_trace_name(),
                     (unsigned long long)dropped);
    for (size_t i = 0; i < recordCount; i++) {
      int n = formatRecord(out + used, room - used, &records[i]);
      if (n > 0 && (size_t)n < room - used) used += (size_t)n;
    }
    dropped = 0;
  }
  recordCount = 0;
  pthread_mutex_unlock(&lock);
  if (length) *length = used;
  return out;
}

TRACE_EXPORT void torchlean_trace_free(char *text) { free(text); }

TRACE_EXPORT void torchlean_trace_stop(void) {
  pthread_mutex_lock(&lock);
  disableAll();
  pthread_mutex_unlock(&lock);
  cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
  pthread_mutex_lock(&lock);
  recording = 0;
  recordCount = 0;
  free(calls);
  calls = NULL;
  callCount = callCapacity = 0;
  pthread_mutex_unlock(&lock);
}

/* ## Injection: CUDA_INJECTION64_PATH */

static void writeAtExit(void) {
  size_t length = 0;
  char *text = torchlean_trace_take(&length);
  const char *path = getenv("TORCHLEAN_TRACE_OUT");
  FILE *f = fopen(path && path[0] ? path : "torchlean-trace.tsv", "w");
  if (f && text) fwrite(text, 1, length, f);
  if (f) fclose(f);
  free(text);
}

/* Called by CUDA when it loads this library through CUDA_INJECTION64_PATH: record the whole
   process and write the records at exit. */
TRACE_EXPORT int InitializeInjection(void) {
  if (torchlean_trace_start() != 0) {
    fprintf(stderr, "torchlean tracer: %s\n", error);
    return 0;
  }
  atexit(writeAtExit);
  return 1;
}
