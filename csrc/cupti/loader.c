/*
 * The profiler's loader of a device tracer (TorchLean/NN/Profiler/Tracer.lean): it opens a shared
 * library with the six exports of csrc/cupti/tracer.c (torchlean_trace_start, _take, _free, _stop,
 * _error and _name) and calls them for `Tracer.library`. It is linked into every executable that
 * imports a module of TorchLean.NN (`torchlean_tracer_loader` in the lakefile) and needs nothing
 * but the C library's dynamic loader, so a program that never asks for kernels never loads a
 * tracer, CUPTI or any other library through it. A process loads one tracer library: a second path
 * is refused.
 */
#include <lean/lean.h>

#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>

typedef struct {
  void *handle;
  int (*start)(void);
  char *(*take)(size_t *);
  void (*release)(char *);
  void (*stop)(void);
  const char *(*error)(void);
  const char *(*name)(void);
  char path[4096];
} Library;

static Library library;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

static lean_obj_res fail(const char *message) {
  return lean_io_result_mk_error(lean_mk_io_user_error(lean_mk_string(message)));
}

/* Open the tracer library at `path` once, and return its name. */
LEAN_EXPORT lean_obj_res torchlean_tracer_load(b_lean_obj_arg path) {
  const char *file = lean_string_cstr(path);
  char message[4352];
  pthread_mutex_lock(&lock);
  if (library.handle) {
    int same = strcmp(library.path, file) == 0;
    pthread_mutex_unlock(&lock);
    if (!same) {
      snprintf(message, sizeof message, "the tracer %s is loaded already, not %s", library.path,
               file);
      return fail(message);
    }
    return lean_io_result_mk_ok(lean_mk_string(library.name()));
  }
  void *handle = dlopen(file, RTLD_NOW | RTLD_LOCAL);
  if (!handle) {
    const char *why = dlerror();
    snprintf(message, sizeof message, "cannot load the tracer %s: %s", file, why ? why : "?");
    pthread_mutex_unlock(&lock);
    return fail(message);
  }
  Library l = {handle};
  *(void **)&l.start = dlsym(handle, "torchlean_trace_start");
  *(void **)&l.take = dlsym(handle, "torchlean_trace_take");
  *(void **)&l.release = dlsym(handle, "torchlean_trace_free");
  *(void **)&l.stop = dlsym(handle, "torchlean_trace_stop");
  *(void **)&l.error = dlsym(handle, "torchlean_trace_error");
  *(void **)&l.name = dlsym(handle, "torchlean_trace_name");
  if (!l.start || !l.take || !l.release || !l.stop || !l.error || !l.name) {
    dlclose(handle);
    pthread_mutex_unlock(&lock);
    snprintf(message, sizeof message, "%s lacks the exports of a TorchLean tracer", file);
    return fail(message);
  }
  snprintf(l.path, sizeof l.path, "%s", file);
  library = l;
  pthread_mutex_unlock(&lock);
  return lean_io_result_mk_ok(lean_mk_string(library.name()));
}

static int loaded(void) {
  pthread_mutex_lock(&lock);
  int ok = library.handle != NULL;
  pthread_mutex_unlock(&lock);
  return ok;
}

/* Start recording, or fail with the tracer's reason. */
LEAN_EXPORT lean_obj_res torchlean_tracer_start(void) {
  if (!loaded()) return fail("no tracer is loaded");
  if (library.start() != 0) return fail(library.error());
  return lean_io_result_mk_ok(lean_box(0));
}

/* The records since the start or the last take, as the tracer's text. */
LEAN_EXPORT lean_obj_res torchlean_tracer_take(void) {
  if (!loaded()) return fail("no tracer is loaded");
  size_t length = 0;
  char *text = library.take(&length);
  if (!text) return fail("the tracer ran out of memory");
  lean_object *out = lean_mk_string_from_bytes(text, length);
  library.release(text);
  return lean_io_result_mk_ok(out);
}

/* Stop recording. */
LEAN_EXPORT lean_obj_res torchlean_tracer_stop(void) {
  if (loaded()) library.stop();
  return lean_io_result_mk_ok(lean_box(0));
}
