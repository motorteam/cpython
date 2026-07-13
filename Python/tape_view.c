/*
 * tape_view.c - the call tree of a replayed run, and a viewer for it
 *
 * The equivalent of `watt tape view`. Watt gets its call tree by recompiling the
 * program with span_enter/span_exit imports and replaying against that
 * instrumented build; the tree is *never* stored on the tape. We do the same,
 * but Python hands us the instrumentation for free -- sys.monitoring's PY_START,
 * PY_RETURN, CALL and C_RETURN events -- so the tape stays small and the tree is
 * re-derived on demand.
 *
 * Two hard rules:
 *
 *   1. The tracer must never execute user Python code. We are inside a replay; a
 *      user-defined __repr__ that called time.time() would consume a tape entry
 *      and manufacture a divergence out of nothing. So every value is formatted
 *      in C (fmt_value), and arguments are read straight out of the frame's
 *      localsplus array -- never through PyFrame_GetLocals, which since 3.13
 *      returns a live proxy backed by Python machinery.
 *
 *   2. The callback is a PyObject, but it is not Python code: it is a bare
 *      vectorcall struct, cloned from _PyLegacyEventHandler in legacy_tracing.c.
 *      Registering it executes no bytecode.
 */

#include "Python.h"
#include "pycore_call.h"
#include "pycore_cell.h"           // PyCell_GET
#include "pycore_code.h"           // _PyLocals_GetKind
#include "pycore_frame.h"          // _PyInterpreterFrame
#include "pycore_instruments.h"    // _PyMonitoring_RegisterCallback
#include "pycore_interpframe.h"    // _PyFrame_GetCode
#include "pycore_interp.h"          // PyInterpreterState.monitoring_tool_names
#include "pycore_pystate.h"        // _PyThreadState_GET
#include "pycore_tape.h"
#include "pycore_tape_view.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>

/* Tool ids 0-2 and 5 are spoken for (debugger, coverage, profiler, optimizer);
 * 3 and 4 are unassigned. Taking 3 means we never collide with pdb or coverage. */
#define TAPE_TOOL_ID 3

/* Lines of source shown above and below the call site -- Watt's SOURCE_CONTEXT. */
#define VIEW_SOURCE_CONTEXT 4

typedef enum {
    SPAN_RETURNED,   /* the call returned normally */
    SPAN_ESCAPED     /* unwound by an exception, or still open when the run ended */
} span_state;

typedef struct {
    int parent;
    int *children;
    size_t n_children, cap_children;

    char *label;     /* "Oracle.ask", "ask", "<module>" */
    char *args;      /* "prompt='\\nSpeak your name, mortal: '" */
    char *rv;        /* rendered return value; NULL while open */
    char *file;
    int line;

    int depth;
    int is_c;
    span_state state;
} view_node;

static struct {
    view_node *nodes;
    size_t n, cap;

    int open;        /* the innermost span currently on the stack */
    int enabled;
    int tracing;
    int in_hook;     /* re-entrancy guard */
} view;

/*
 * Trace exactly when the tape is live.
 *
 * _PyTape_Replaying() is false while the tape is paused, and it is paused across
 * the interpreter's preamble and across every import -- i.e. across everything
 * that is *loading* the program rather than running it. Without this gate the
 * tree opens on zipimporter and path hooks instead of on the user's code.
 *
 * The pause is properly nested, so a frame entered while live also returns while
 * live: the span stack cannot go out of balance.
 */
#define VIEW_LIVE() (view.tracing && !view.in_hook && _PyTape_Replaying())

/* ---- Strings ------------------------------------------------------------- */

static char *
dupstr(const char *s)
{
    if (s == NULL) {
        return NULL;
    }
    size_t n = strlen(s) + 1;
    char *out = PyMem_RawMalloc(n);
    if (out == NULL) {
        Py_FatalError("tape_view: out of memory");
    }
    memcpy(out, s, n);
    return out;
}

/* ---- Value formatting, without running a line of Python ------------------- */

static void
fmt_str(PyObject *v, char *out, size_t cap)
{
    Py_ssize_t len = 0;
    const char *p = PyUnicode_AsUTF8AndSize(v, &len);
    if (p == NULL) {
        PyErr_Clear();
        snprintf(out, cap, "<str>");
        return;
    }
    size_t o = 0;
    out[o++] = '\'';
    for (Py_ssize_t i = 0; i < len && o < cap - 8; i++) {
        unsigned char c = (unsigned char)p[i];
        switch (c) {
          case '\n': out[o++] = '\\'; out[o++] = 'n'; break;
          case '\t': out[o++] = '\\'; out[o++] = 't'; break;
          case '\'': out[o++] = '\\'; out[o++] = '\''; break;
          case '\\': out[o++] = '\\'; out[o++] = '\\'; break;
          default:
            if (c >= 0x80 || (c >= 0x20 && c < 0x7f)) {
                out[o++] = (char)c;
            }
            else {
                o += (size_t)snprintf(out + o, cap - o, "\\x%02x", c);
            }
        }
    }
    if (o >= cap - 8) {
        out[o++] = '.'; out[o++] = '.'; out[o++] = '.';
    }
    out[o++] = '\'';
    out[o] = '\0';
}

/*
 * Watt renders a value from its static type. Python has none, so we switch on
 * the concrete type. Crucially this calls no user code: __repr__ and __str__ are
 * off limits inside a replay.
 */
static void
fmt_value(PyObject *v, char *out, size_t cap)
{
    if (v == NULL) {
        snprintf(out, cap, "<unset>");
        return;
    }
    if (v == Py_None)  { snprintf(out, cap, "None");  return; }
    if (v == Py_True)  { snprintf(out, cap, "True");  return; }
    if (v == Py_False) { snprintf(out, cap, "False"); return; }

    if (PyLong_CheckExact(v)) {
        int overflow = 0;
        long long n = PyLong_AsLongLongAndOverflow(v, &overflow);
        if (overflow) {
            snprintf(out, cap, "<int>");
        }
        else {
            snprintf(out, cap, "%lld", n);
        }
        return;
    }
    if (PyFloat_CheckExact(v)) {
        snprintf(out, cap, "%g", PyFloat_AS_DOUBLE(v));
        return;
    }
    if (PyUnicode_CheckExact(v)) {
        fmt_str(v, out, cap);
        return;
    }
    if (PyBytes_CheckExact(v)) {
        snprintf(out, cap, "<%zd bytes>", PyBytes_GET_SIZE(v));
        return;
    }
    if (PyList_CheckExact(v)) {
        snprintf(out, cap, "[%zd items]", PyList_GET_SIZE(v));
        return;
    }
    if (PyTuple_CheckExact(v)) {
        snprintf(out, cap, "(%zd items)", PyTuple_GET_SIZE(v));
        return;
    }
    if (PyDict_CheckExact(v)) {
        snprintf(out, cap, "{%zd pairs}", PyDict_GET_SIZE(v));
        return;
    }
    /* tp_name is a plain C string on the type; no user code runs. */
    snprintf(out, cap, "<%s>", Py_TYPE(v)->tp_name);
}

/* ---- Tree ---------------------------------------------------------------- */

static int
node_new(int parent)
{
    if (view.n == view.cap) {
        view.cap = view.cap ? view.cap * 2 : 1024;
        view.nodes = PyMem_RawRealloc(view.nodes, view.cap * sizeof(view_node));
        if (view.nodes == NULL) {
            Py_FatalError("tape_view: out of memory");
        }
    }
    view_node *n = &view.nodes[view.n];
    memset(n, 0, sizeof(*n));
    n->parent = parent;
    n->line = -1;
    n->state = SPAN_ESCAPED;   /* until proven otherwise, as in Watt */
    return (int)view.n++;
}

static void
node_add_child(int parent, int child)
{
    if (parent < 0) {
        return;
    }
    view_node *p = &view.nodes[parent];
    if (p->n_children == p->cap_children) {
        p->cap_children = p->cap_children ? p->cap_children * 2 : 4;
        p->children = PyMem_RawRealloc(p->children, p->cap_children * sizeof(int));
        if (p->children == NULL) {
            Py_FatalError("tape_view: out of memory");
        }
    }
    p->children[p->n_children++] = child;
}

/*
 * The declared parameters and their values at entry, read straight out of the
 * frame's fast-locals array.
 *
 * Deliberately NOT PyFrame_GetLocals: since 3.13 that returns a live
 * FrameLocalsProxy whose access goes through Python machinery. This is pure
 * pointer arithmetic and runs no bytecode.
 *
 * The one subtlety is cells: a parameter captured by a closure is stored as a
 * PyCellObject, not as the value. _PyLocals_GetKind says so, but per GH-128396
 * the kind is not always trustworthy -- so check PyCell_Check as well.
 */
static char *
capture_args(_PyInterpreterFrame *f)
{
    PyCodeObject *co = _PyFrame_GetCode(f);
    if (co == NULL) {
        return NULL;
    }
    int nargs = co->co_argcount + co->co_kwonlyargcount;
    if (nargs <= 0) {
        return NULL;
    }

    char buf[768];
    size_t o = 0;

    for (int i = 0; i < nargs && o < sizeof(buf) - 80; i++) {
        PyObject *name = PyTuple_GET_ITEM(co->co_localsplusnames, i);  /* borrowed */
        PyObject *val = PyStackRef_AsPyObjectBorrow(f->localsplus[i]);

        if (val != NULL && PyCell_Check(val)) {
            _PyLocals_Kind kind = _PyLocals_GetKind(co->co_localspluskinds, i);
            if (kind & (CO_FAST_CELL | CO_FAST_FREE)) {
                val = PyCell_GET(val);
            }
        }

        char rendered[192];
        fmt_value(val, rendered, sizeof(rendered));

        const char *nm = PyUnicode_AsUTF8(name);
        if (nm == NULL) {
            PyErr_Clear();
            continue;
        }
        o += (size_t)snprintf(buf + o, sizeof(buf) - o, "%s%s=%s",
                              o ? ", " : "", nm, rendered);
    }
    return o ? dupstr(buf) : NULL;
}

static void
enter_python(_PyInterpreterFrame *f)
{
    PyCodeObject *co = _PyFrame_GetCode(f);
    int id = node_new(view.open);
    node_add_child(view.open, id);

    view_node *n = &view.nodes[id];
    n->depth = view.open < 0 ? 0 : view.nodes[view.open].depth + 1;
    n->is_c = 0;

    /* co_qualname gives "Class.method" where co_name gives only "method". */
    const char *qn = co ? PyUnicode_AsUTF8(co->co_qualname) : NULL;
    if (qn == NULL) {
        PyErr_Clear();
        qn = "?";
    }
    n->label = dupstr(qn);
    n->args = capture_args(f);

    if (co != NULL) {
        const char *file = PyUnicode_AsUTF8(co->co_filename);
        if (file == NULL) {
            PyErr_Clear();
        }
        else {
            n->file = dupstr(file);
        }
        n->line = co->co_firstlineno;
    }

    view.open = id;
}

static void
enter_c(PyObject *callable)
{
    int id = node_new(view.open);
    node_add_child(view.open, id);

    view_node *n = &view.nodes[id];
    n->depth = view.open < 0 ? 0 : view.nodes[view.open].depth + 1;
    n->is_c = 1;

    /* Name it by switching on the concrete callable type. Reading tp_name /
     * ml_name is C-level; asking for __qualname__ would be an attribute lookup,
     * which can run Python -- and must not, inside a replay. */
    const char *name = NULL;
    if (PyCFunction_Check(callable)) {
        name = ((PyCFunctionObject *)callable)->m_ml->ml_name;
    }
    else if (Py_IS_TYPE(callable, &PyMethodDescr_Type)) {
        name = ((PyMethodDescrObject *)callable)->d_method->ml_name;
    }
    else if (PyType_Check(callable)) {
        name = ((PyTypeObject *)callable)->tp_name;
    }
    else {
        name = Py_TYPE(callable)->tp_name;
    }
    n->label = dupstr(name ? name : "?");

    /*
     * A C call has no return value available to us.
     *
     * sys.monitoring's C_RETURN fires with (code, offset, callable, arg0) -- the
     * *callable*, not the result (Python/bytecodes.c) -- and the legacy profile
     * API does the same. Ruby's RUBY_EVENT_C_RETURN does carry the value, which
     * is why the Ruby viewer can show `IO#write ↦ 26` and this one cannot.
     * Getting it would mean patching bytecodes.c and regenerating the cases.
     */
    n->state = SPAN_RETURNED;
    n->rv = NULL;
    view.open = id;
}

static void
exit_span(PyObject *retval)
{
    if (view.open < 0) {
        return;
    }
    view_node *n = &view.nodes[view.open];
    if (retval != NULL) {
        char rendered[192];
        fmt_value(retval, rendered, sizeof(rendered));
        n->rv = dupstr(rendered);
    }
    n->state = SPAN_RETURNED;
    view.open = n->parent;
}

/* ---- The monitoring callbacks -------------------------------------------- */

/* Cloned from _PyLegacyEventHandler (Python/legacy_tracing.c): a bare
 * vectorcall struct, so the "callback" executes no bytecode. */
typedef struct {
    PyObject_HEAD
    vectorcallfunc vectorcall;
} tape_event_handler;

static PyObject *
on_py_start(PyObject *self, PyObject *const *args, size_t nargsf, PyObject *kwnames)
{
    if (!VIEW_LIVE()) {
        Py_RETURN_NONE;
    }
    view.in_hook = 1;
    PyThreadState *tstate = _PyThreadState_GET();
    if (tstate->current_frame != NULL) {
        enter_python(tstate->current_frame);
    }
    view.in_hook = 0;
    Py_RETURN_NONE;
}

static PyObject *
on_py_return(PyObject *self, PyObject *const *args, size_t nargsf, PyObject *kwnames)
{
    if (!VIEW_LIVE()) {
        Py_RETURN_NONE;
    }
    view.in_hook = 1;
    /* (code, instruction_offset, retval) */
    PyObject *retval = (PyVectorcall_NARGS(nargsf) >= 3) ? args[2] : NULL;
    exit_span(retval);
    view.in_hook = 0;
    Py_RETURN_NONE;
}

static PyObject *
on_call(PyObject *self, PyObject *const *args, size_t nargsf, PyObject *kwnames)
{
    if (!VIEW_LIVE()) {
        Py_RETURN_NONE;
    }
    /* CALL fires for Python callables too, but those get a PY_START of their own
     * -- recording both would double every Python frame. Only C callables need
     * this event, and they are the ones with no PY_START. */
    if (PyVectorcall_NARGS(nargsf) >= 3) {
        PyObject *callable = args[2];
        if (!PyFunction_Check(callable) && !PyMethod_Check(callable)) {
            view.in_hook = 1;
            enter_c(callable);
            view.in_hook = 0;
        }
    }
    Py_RETURN_NONE;
}

static PyObject *
on_c_return(PyObject *self, PyObject *const *args, size_t nargsf, PyObject *kwnames)
{
    if (!VIEW_LIVE()) {
        Py_RETURN_NONE;
    }
    view.in_hook = 1;
    exit_span(NULL);   /* no return value is available -- see enter_c */
    view.in_hook = 0;
    Py_RETURN_NONE;
}

static PyTypeObject tape_event_handler_type = {
    PyVarObject_HEAD_INIT(&PyType_Type, 0)
    "tape.event_handler",
    sizeof(tape_event_handler),
    .tp_vectorcall_offset = offsetof(tape_event_handler, vectorcall),
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_VECTORCALL
              | Py_TPFLAGS_DISALLOW_INSTANTIATION,
    .tp_call = PyVectorcall_Call,
};

static int
register_event(int event_id, vectorcallfunc fn)
{
    tape_event_handler *cb = PyObject_New(tape_event_handler, &tape_event_handler_type);
    if (cb == NULL) {
        return -1;
    }
    cb->vectorcall = fn;
    Py_XDECREF(_PyMonitoring_RegisterCallback(TAPE_TOOL_ID, event_id, (PyObject *)cb));
    Py_DECREF(cb);
    return 0;
}

void
_PyTapeView_Enable(void)
{
    /* Setting the viewer up is not the program's behavior -- and if it fails,
     * PyErr_Print writes to stderr, which the tape would capture as an io.write
     * the recording never made. Pause the tape for the duration. */
    _PyTape_PushImport();

    /* A static type still needs readying before PyObject_New: legacy_tracing's
     * equivalent is readied during interpreter init, ours is not. */
    if (PyType_Ready(&tape_event_handler_type) < 0) {
        PyErr_Print();
        _PyTape_PopImport();
        return;
    }

    /* Claim the tool id. sys.monitoring refuses callbacks on a tool that is "not
     * in use", and the acquire step (sys.monitoring.use_tool_id) has no C entry
     * point -- but the state it sets is just this name slot. Tool 3 is one of the
     * two unassigned ids, so nothing else can be holding it. */
    PyInterpreterState *interp = _PyInterpreterState_GET();
    if (interp->monitoring_tool_names[TAPE_TOOL_ID] == NULL) {
        PyObject *nm = PyUnicode_FromString("tape");
        if (nm == NULL) {
            PyErr_Print();
            _PyTape_PopImport();
            return;
        }
        interp->monitoring_tool_names[TAPE_TOOL_ID] = nm;
    }

    view.enabled = 1;
    view.tracing = 1;

    /* Top-level code emits no CALL of its own, so without a synthetic root every
     * top-level call would be its own tree. Watt's viewer shows one trunk. */
    view.open = node_new(-1);
    view.nodes[view.open].label = dupstr("<module>");
    view.nodes[view.open].state = SPAN_RETURNED;

    if (register_event(PY_MONITORING_EVENT_PY_START, (vectorcallfunc)on_py_start) < 0 ||
        register_event(PY_MONITORING_EVENT_PY_RETURN, (vectorcallfunc)on_py_return) < 0 ||
        register_event(PY_MONITORING_EVENT_CALL, (vectorcallfunc)on_call) < 0 ||
        register_event(PY_MONITORING_EVENT_C_RETURN, (vectorcallfunc)on_c_return) < 0)
    {
        PyErr_Print();
        view.enabled = view.tracing = 0;
        _PyTape_PopImport();
        return;
    }

    /* C_RETURN only fires if CALL is also enabled -- hence CALL in the set even
     * though we use it solely to spot C callables. */
    _PyMonitoringEventSet events =
        (1 << PY_MONITORING_EVENT_PY_START) |
        (1 << PY_MONITORING_EVENT_PY_RETURN) |
        (1 << PY_MONITORING_EVENT_CALL) |
        (1 << PY_MONITORING_EVENT_C_RETURN);

    if (_PyMonitoring_SetEvents(TAPE_TOOL_ID, events) < 0) {
        PyErr_Print();
        view.enabled = view.tracing = 0;
    }

    _PyTape_PopImport();
}

int
_PyTapeView_Enabled(void)
{
    return view.enabled;
}

void
_PyTapeView_Stop(void)
{
    if (!view.tracing) {
        return;
    }
    view.tracing = 0;
    if (_PyMonitoring_SetEvents(TAPE_TOOL_ID, 0) < 0) {
        PyErr_Clear();
    }
}

/* ---- Rendering ----------------------------------------------------------- */

static int *rows;
static size_t n_rows, cap_rows;
static char *expanded;

static void
rows_push(int id)
{
    if (n_rows == cap_rows) {
        cap_rows = cap_rows ? cap_rows * 2 : 256;
        rows = PyMem_RawRealloc(rows, cap_rows * sizeof(int));
        if (rows == NULL) {
            Py_FatalError("tape_view: out of memory");
        }
    }
    rows[n_rows++] = id;
}

static void
rows_walk(int id)
{
    rows_push(id);
    if (!expanded[id]) {
        return;
    }
    view_node *n = &view.nodes[id];
    for (size_t i = 0; i < n->n_children; i++) {
        rows_walk(n->children[i]);
    }
}

static void
rows_rebuild(void)
{
    n_rows = 0;
    for (size_t i = 0; i < view.n; i++) {
        if (view.nodes[i].parent < 0) {
            rows_walk((int)i);
        }
    }
}

/* `func(a=1, b=2) ↦ rv`, or ` ↗` for a span an exception unwound. */
static void
row_text(int id, char *out, size_t cap)
{
    view_node *n = &view.nodes[id];
    size_t o = 0;
    for (int i = 0; i < n->depth && o < cap - 4; i++) {
        o += (size_t)snprintf(out + o, cap - o, "  ");
    }
    const char *marker = n->n_children ? (expanded[id] ? "▾ " : "▸ ") : "  ";
    o += (size_t)snprintf(out + o, cap - o, "%s%s", marker, n->label ? n->label : "?");
    if (n->args) {
        o += (size_t)snprintf(out + o, cap - o, "(%s)", n->args);
    }
    if (n->state == SPAN_ESCAPED) {
        snprintf(out + o, cap - o, " ↗");
    }
    else if (n->rv) {
        snprintf(out + o, cap - o, " ↦ %s", n->rv);
    }
}

/* ---- Terminal ------------------------------------------------------------ */

static struct termios saved_term;
static int raw_mode;

static void
term_raw(void)
{
    if (tcgetattr(STDIN_FILENO, &saved_term) < 0) {
        return;
    }
    struct termios t = saved_term;
    t.c_lflag &= ~(tcflag_t)(ICANON | ECHO);
    t.c_cc[VMIN] = 1;
    t.c_cc[VTIME] = 0;
    tcsetattr(STDIN_FILENO, TCSAFLUSH, &t);
    raw_mode = 1;
    fputs("\x1b[?1049h", stdout);   /* alternate screen, as ratatui does */
}

static void
term_restore(void)
{
    if (!raw_mode) {
        return;
    }
    fputs("\x1b[?1049l\x1b[?25h", stdout);
    fflush(stdout);
    tcsetattr(STDIN_FILENO, TCSAFLUSH, &saved_term);
    raw_mode = 0;
}

static void
term_size(int *w, int *h)
{
    struct winsize ws;
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_row > 0) {
        *w = ws.ws_col;
        *h = ws.ws_row;
    }
    else {
        *w = 80;
        *h = 24;
    }
}

/* Print the call site with context, the definition line marked. Read with plain
 * stdio: the viewer runs after the replay, and a read through _Py_read would try
 * to take an entry off a finished tape. */
static int
draw_source(int id, int top, int height, int width)
{
    /* A C call has no source of its own. Show the nearest enclosing Python frame
     * instead of an empty pane -- that is the code that made the call, which is
     * what the reader wants to see. */
    while (id >= 0 && view.nodes[id].file == NULL) {
        id = view.nodes[id].parent;
    }
    if (id < 0) {
        printf("\x1b[%d;1H\x1b[7m %-*s\x1b[0m", top, width - 1, "(no source)");
        return top + 1;
    }

    view_node *n = &view.nodes[id];
    int row = top;

    printf("\x1b[%d;1H\x1b[7m %-*s\x1b[0m", row++, width - 1,
           n->file ? n->file : "(no source)");
    if (n->file == NULL || n->line < 1) {
        return row;
    }

    FILE *f = fopen(n->file, "r");
    if (f == NULL) {
        printf("\x1b[%d;1H  (cannot read %s)", row++, n->file);
        return row;
    }

    int from = n->line - VIEW_SOURCE_CONTEXT;
    if (from < 1) {
        from = 1;
    }
    int to = n->line + VIEW_SOURCE_CONTEXT;

    char line[512];
    int lineno = 0;
    while (fgets(line, sizeof(line), f) && lineno < to && row < top + height) {
        lineno++;
        if (lineno < from) {
            continue;
        }
        line[strcspn(line, "\n")] = '\0';
        if (lineno == n->line) {
            printf("\x1b[%d;1H\x1b[1;33m%5d │ %.*s\x1b[0m", row++, lineno, width - 9, line);
        }
        else {
            printf("\x1b[%d;1H\x1b[2m%5d │ %.*s\x1b[0m", row++, lineno, width - 9, line);
        }
    }
    fclose(f);
    return row;
}

static void
draw(int cursor, int scroll)
{
    int w, h;
    term_size(&w, &h);
    int tree_h = h * 2 / 3;
    int src_h = h - tree_h - 1;

    fputs("\x1b[2J\x1b[?25l", stdout);
    printf("\x1b[1;1H\x1b[7m python tape view — %zu calls   "
           "j/k move  l/h expand/collapse  q quit \x1b[0m", view.n);

    for (int i = 0; i < tree_h - 1; i++) {
        size_t r = (size_t)(scroll + i);
        if (r >= n_rows) {
            break;
        }
        char text[1024];
        row_text(rows[r], text, sizeof(text));

        int selected = (int)r == cursor;
        view_node *n = &view.nodes[rows[r]];

        printf("\x1b[%d;1H", i + 2);
        if (selected) {
            fputs("\x1b[7m", stdout);
        }
        else if (n->is_c) {
            fputs("\x1b[2m", stdout);   /* C calls recede */
        }
        else if (n->state == SPAN_ESCAPED) {
            fputs("\x1b[31m", stdout);
        }
        printf("%-*.*s\x1b[0m", w - 1, w - 1, text);
    }

    if (n_rows > 0) {
        draw_source(rows[cursor], tree_h + 1, src_h, w);
    }
    fflush(stdout);
}

static void
view_run(void)
{
    expanded = PyMem_RawCalloc(view.n, 1);
    if (expanded == NULL) {
        return;
    }
    /* Open the first two levels: fully collapsed shows nothing useful, fully
     * expanded is a wall. */
    for (size_t i = 0; i < view.n; i++) {
        if (view.nodes[i].depth < 2) {
            expanded[i] = 1;
        }
    }
    rows_rebuild();
    term_raw();

    int cursor = 0, scroll = 0;
    for (;;) {
        int w, h;
        term_size(&w, &h);
        int page = h * 2 / 3 - 1;

        if (cursor < scroll) {
            scroll = cursor;
        }
        if (cursor >= scroll + page) {
            scroll = cursor - page + 1;
        }
        draw(cursor, scroll);

        int c = getchar();
        if (c == 'q' || c == 27 || c == EOF) {
            break;
        }
        int id = rows[cursor];
        switch (c) {
          case 'j':
            if ((size_t)cursor + 1 < n_rows) { cursor++; }
            break;
          case 'k':
            if (cursor > 0) { cursor--; }
            break;
          case 'l':
            if (view.nodes[id].n_children && !expanded[id]) {
                expanded[id] = 1;
                rows_rebuild();
            }
            else if ((size_t)cursor + 1 < n_rows) {
                cursor++;
            }
            break;
          case 'h':
            if (expanded[id] && view.nodes[id].n_children) {
                expanded[id] = 0;
                rows_rebuild();
            }
            else if (view.nodes[id].parent >= 0) {
                for (size_t r = 0; r < n_rows; r++) {
                    if (rows[r] == view.nodes[id].parent) {
                        cursor = (int)r;
                        break;
                    }
                }
            }
            break;
          case 'g': cursor = 0; break;
          case 'G': cursor = (int)n_rows - 1; break;
          default: break;
        }
    }
    term_restore();
}

/* Plain text, for a pipe or a terminal-less run. */
static void
view_dump(void)
{
    int color = isatty(STDOUT_FILENO);
    for (size_t i = 0; i < view.n; i++) {
        view_node *n = &view.nodes[i];
        for (int d = 0; d < n->depth; d++) {
            fputs("  ", stdout);
        }
        printf("%s", n->label ? n->label : "?");
        if (n->args) {
            printf("(%s)", n->args);
        }
        if (n->state == SPAN_ESCAPED) {
            printf(" ↗");
        }
        else if (n->rv) {
            printf(" ↦ %s", n->rv);
        }
        if (n->file && n->line > 0) {
            if (color) {
                printf("   \x1b[2m%s:%d\x1b[0m", n->file, n->line);
            }
            else {
                printf("   %s:%d", n->file, n->line);
            }
        }
        putchar('\n');
    }
}

void
_PyTapeView_Show(void)
{
    if (!view.enabled) {
        return;
    }
    view.enabled = 0;
    _PyTapeView_Stop();

    if (view.n == 0) {
        fputs("[tape] no calls were traced\n", stderr);
        return;
    }
    if (isatty(STDIN_FILENO) && isatty(STDOUT_FILENO)) {
        view_run();
    }
    else {
        view_dump();
    }
}
