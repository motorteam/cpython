#ifndef Py_INTERNAL_TAPE_VIEW_H
#define Py_INTERNAL_TAPE_VIEW_H
/*
 * The call tree of a replayed run, and a viewer for it -- `watt tape view`.
 *
 * The tree is not on the tape. Watt re-derives it by replaying against a
 * trace-instrumented recompilation; we re-derive it from sys.monitoring, which
 * costs nothing to emit and means the tape stays small.
 */
#ifdef __cplusplus
extern "C" {
#endif

#ifndef Py_BUILD_CORE
#  error "this header requires Py_BUILD_CORE define"
#endif

/* Start tracing. Called from Py_RunMain when -X tape_view is given. */
extern void _PyTapeView_Enable(void);

extern int _PyTapeView_Enabled(void);

/*
 * Stop tracing. Must be called as soon as the program's body finishes and
 * before finalization: the hook reads locals off live frames.
 */
extern void _PyTapeView_Stop(void);

/* Render the tree. Pure C -- safe once the interpreter is winding down. */
extern void _PyTapeView_Show(void);

/*
 * Hand the viewer the result of a C call, immediately before the eval loop fires
 * C_RETURN.
 *
 * sys.monitoring's C_RETURN callback receives the *callable*, not the result, so
 * neither it nor the legacy profile API can tell you what a builtin returned --
 * where Ruby's RUBY_EVENT_C_RETURN does carry the value. Changing what C_RETURN
 * means would break legacy_tracing, so instead the eval loop passes the result
 * along this side channel. Called from the three places CPython fires C_RETURN.
 */
/* PyAPI_FUNC, not extern: the eval loop's generated cases are also compiled into
 * _testinternalcapi, and the build hides symbols by default. */
PyAPI_FUNC(void) _PyTapeView_SetCResult(PyObject *res);

#ifdef __cplusplus
}
#endif
#endif /* !Py_INTERNAL_TAPE_VIEW_H */
