#include "server-connect.h"
#include "server-context.h"
#include "server-http.h"
#include "server-models.h"
#include "server-cors-proxy.h"
#include "server-stream.h"
#include "server-tools.h"

#include "arg.h"
#include "build-info.h"
#include "common.h"
#include "fit.h"
#include "llama.h"
#include "log.h"

#include <algorithm>
#include <atomic>
#include <clocale>
#include <cerrno>
#include <cstring>
#include <exception>
#include <filesystem>
#include <mutex>
#include <set>
#include <signal.h>
#include <thread> // for std::thread::hardware_concurrency
#include <unordered_map>

#if defined(_WIN32)
#include <windows.h>
#include <process.h>
#else
#include <sched.h>
#include <unistd.h>
#endif

static std::function<void(int)> shutdown_handler;
static std::atomic_flag is_terminating = ATOMIC_FLAG_INIT;

static inline void signal_handler(int signal) {
    if (is_terminating.test_and_set()) {
        // in case it hangs, we can force terminate the server by hitting Ctrl+C twice
        // this is for better developer experience, we can remove when the server is stable enough
        fprintf(stderr, "Received second interrupt, terminating immediately.\n");
        exit(1);
    }

    shutdown_handler(signal);
}

// how the server is run; everything is on when it is the llama-server binary
struct server_run_opts {
    bool install_signal_handlers = true; // off when embedded in llama-cli, which handles them itself
    bool resolve_model           = true; // download / resolve -hf and docker models; off when the caller did it already
};

// satisfies -Wmissing-declarations (used by llama command)
int llama_server(int argc, char ** argv);

// to be used via CLI (argc / argv are used by router mode only)
int llama_server(common_params & params, int argc, char ** argv);
void llama_server_terminate();
void llama_server_terminate() {
    if (shutdown_handler) {
        shutdown_handler(0);
    }
}


// wrapper function that handles exceptions and logs errors
// this is to make sure handler_t never throws exceptions; instead, it returns an error response
static server_http_context::handler_t ex_wrapper(server_http_context::handler_t func) {
    return [func = std::move(func)](const server_http_req & req) -> server_http_res_ptr {
        std::string message;
        error_type error;
        try {
            return func(req);
        } catch (const std::invalid_argument & e) {
            // treat invalid_argument as invalid request (400)
            error = ERROR_TYPE_INVALID_REQUEST;
            message = e.what();
        } catch (const common_json_error & e) {
            // JSON parse and type errors are invalid requests (400)
            error = ERROR_TYPE_INVALID_REQUEST;
            message = e.what();
        } catch (const std::exception & e) {
            // treat other exceptions as server error (500)
            error = ERROR_TYPE_SERVER;
            message = e.what();
        } catch (...) {
            error = ERROR_TYPE_SERVER;
            message = "unknown error";
        }

        auto res = std::make_unique<server_http_res>();
        res->status = 500;
        try {
            json error_data = format_error_response(message, error);
            res->status = json_value(error_data, "code", 500);
            res->data = safe_json_to_str({{ "error", error_data }});
            SRV_WRN("got exception: %s\n", res->data.c_str());
        } catch (const std::exception & e) {
            SRV_ERR("got another exception: %s | while handling exception: %s\n", e.what(), message.c_str());
            res->data = "Internal Server Error";
        }
        return res;
    };
}

//
// shared by every role
//

static server_role_type server_role_detect(const common_params & params, server_role & role) {
    if (role.is_managed_by_router()) {
        return role.get_role();
    }
    // a server given no model is a router
    const bool has_model = !params.model.path.empty()
                        || !params.model.url.empty()
                        || !params.model.hf_repo.empty()
                        || !params.model.docker_repo.empty();
    return has_model ? SERVER_ROLE_INSTANCE : SERVER_ROLE_ROUTER;
}

// adjust the params for the role; returns false on a configuration error
static bool server_prepare_params(common_params & params, server_role_type role_type) {
    if (role_type != SERVER_ROLE_ROUTER) {
        // validate batch size for embeddings
        // embeddings require all tokens to be processed in a single ubatch
        // see https://github.com/ggml-org/llama.cpp/issues/12836
        if (params.embedding && params.n_batch > params.n_ubatch) {
            SRV_WRN("embeddings enabled with n_batch (%d) > n_ubatch (%d)\n", params.n_batch, params.n_ubatch);
            SRV_WRN("setting n_batch = n_ubatch = %d to avoid assertion failure\n", params.n_ubatch);
            params.n_batch = params.n_ubatch;
        }

        if (params.n_parallel < 0) {
            SRV_TRC("%s", "n_parallel is set to auto, using n_parallel = 4 and kv_unified = true\n");

            params.n_parallel = 4;
            params.kv_unified = true;
        }
    }

    // size the KV pool from --kv-unified-per-slot, unless the user pinned it with -c
    // or with -c 0 for max context
    const bool ctx_pool_auto_sized = params.kv_unified_per_slot > 0 &&
                                     params.n_ctx == 0 &&
                                     (uint32_t) params.fit_params_min_ctx != UINT32_MAX;

    if (ctx_pool_auto_sized) {
        params.n_ctx = params.n_parallel * params.kv_unified_per_slot;
        SRV_INF("--kv-unified-per-slot: sizing KV pool to n_parallel * kv_unified_per_slot = %d * %d = %d\n", params.n_parallel,
                params.kv_unified_per_slot, params.n_ctx);
    }

    // for consistency between server router mode and single-model mode, we set the same model name as alias
    auto model_name = params.model.get_name();
    if (params.model_alias.empty() && !model_name.empty()) {
        params.model_alias.insert(model_name);
    }

    // check early, so a missing llama-connect fails-fast
    if (params.server_connect) {
        const std::string reason = server_connect::unavailable_reason(params);
        if (!reason.empty()) {
            SRV_ERR("--connect is not available: %s\n", reason.c_str());
            return false;
        }
        params.server_connect_code = server_connect::resolve_code(params.server_connect_code);
    } else if (!params.server_connect_code.empty()) {
        // the code is only meaningful while the tunnel runs, and /props keys off it being set
        SRV_WRN("%s", "--connect-code is ignored without --connect\n");
        params.server_connect_code.clear();
    }

    return true;
}

// the API of every server; a router points the handlers in routes at its proxies before calling this
static void server_register_routes(server_http_context & ctx_http, server_routes & routes) {
    ctx_http.get ("/health",                   ex_wrapper(routes.get_health)); // public endpoint (no API key check)
    ctx_http.get ("/v1/health",                ex_wrapper(routes.get_health)); // public endpoint (no API key check)
    ctx_http.get ("/metrics",                  ex_wrapper(routes.get_metrics));
    ctx_http.get ("/props",                    ex_wrapper(routes.get_props));
    ctx_http.post("/props",                    ex_wrapper(routes.post_props));
    ctx_http.get ("/models",                   ex_wrapper(routes.get_models));
    ctx_http.get ("/v1/models",                ex_wrapper(routes.get_models));
    ctx_http.post("/completion",               ex_wrapper(routes.post_completions)); // legacy
    ctx_http.post("/completions",              ex_wrapper(routes.post_completions));
    ctx_http.post("/v1/completions",           ex_wrapper(routes.post_completions_oai));
    ctx_http.post("/chat/completions",         ex_wrapper(routes.post_chat_completions));
    ctx_http.post("/v1/chat/completions",      ex_wrapper(routes.post_chat_completions));
    ctx_http.post("/v1/chat/completions/control", ex_wrapper(routes.post_control));
    ctx_http.post("/v1/responses",             ex_wrapper(routes.post_responses_oai));
    ctx_http.post("/responses",                ex_wrapper(routes.post_responses_oai));
    ctx_http.post("/v1/audio/transcriptions",  ex_wrapper(routes.post_transcriptions_oai));
    ctx_http.post("/audio/transcriptions",     ex_wrapper(routes.post_transcriptions_oai));
    ctx_http.post("/tts",                      ex_wrapper(routes.post_tts));
    ctx_http.post("/v1/audio/speech",          ex_wrapper(routes.post_speech_oai));
    ctx_http.post("/audio/speech",             ex_wrapper(routes.post_speech_oai));
    ctx_http.ws  ("/v1/realtime",              routes.ws_realtime);
    ctx_http.post("/v1/messages",              ex_wrapper(routes.post_anthropic_messages)); // anthropic messages API
    ctx_http.post("/infill",                   ex_wrapper(routes.post_infill));
    ctx_http.post("/embedding",                ex_wrapper(routes.post_embeddings)); // legacy
    ctx_http.post("/embeddings",               ex_wrapper(routes.post_embeddings));
    ctx_http.post("/v1/embeddings",            ex_wrapper(routes.post_embeddings_oai));
    ctx_http.post("/rerank",                   ex_wrapper(routes.post_rerank));
    ctx_http.post("/reranking",                ex_wrapper(routes.post_rerank));
    ctx_http.post("/v1/rerank",                ex_wrapper(routes.post_rerank));
    ctx_http.post("/v1/reranking",             ex_wrapper(routes.post_rerank));
    ctx_http.post("/v1/systemone",             ex_wrapper(routes.post_systemone));
    ctx_http.post("/tokenize",                 ex_wrapper(routes.post_tokenize));
    ctx_http.post("/detokenize",               ex_wrapper(routes.post_detokenize));
    ctx_http.post("/apply-template",           ex_wrapper(routes.post_apply_template));
    // token counting
    ctx_http.post("/chat/completions/input_tokens",    ex_wrapper(routes.post_chat_completions_tok));
    ctx_http.post("/v1/chat/completions/input_tokens", ex_wrapper(routes.post_chat_completions_tok));
    ctx_http.post("/responses/input_tokens",           ex_wrapper(routes.post_responses_tok_oai));
    ctx_http.post("/v1/responses/input_tokens",        ex_wrapper(routes.post_responses_tok_oai));
    ctx_http.post("/v1/messages/count_tokens",         ex_wrapper(routes.post_anthropic_count_tokens)); // anthropic token counting
    // LoRA adapters hotswap
    ctx_http.get ("/lora-adapters",            ex_wrapper(routes.get_lora_adapters));
    ctx_http.post("/lora-adapters",            ex_wrapper(routes.post_lora_adapters));
    // Save & load slots
    ctx_http.get ("/slots",                    ex_wrapper(routes.get_slots));
    ctx_http.post("/slots/:id_slot",           ex_wrapper(routes.post_slots));

    // Google Cloud Platform (Vertex AI) compat
    ctx_http.register_gcp_compat();
}

// resumable streaming, see server-stream.h: an instance binds the local session factories,
// a router binds proxies that resolve the owning child
static void server_register_stream_routes(
        server_http_context & ctx_http,
        const server_http_context::handler_t & stream_get,
        const server_http_context::handler_t & streams_lookup,
        const server_http_context::handler_t & stream_delete) {
    ctx_http.get ("/v1/stream",                ex_wrapper(stream_get));
    ctx_http.post("/v1/streams/lookup",        ex_wrapper(streams_lookup));
    ctx_http.del ("/v1/stream",                ex_wrapper(stream_delete));
}

// the features behind a flag, and the warning about the ones that must not face untrusted clients
// returns false when one of them fails to start
static bool server_setup_features(
        server_http_context & ctx_http,
        const common_params & params,
        server_mcp & mcp_mgr,
        server_tools & tools,
        server_role_type role_type) {
    // return 403 for disabled features
    server_http_context::handler_t res_403 = [](const server_http_req &) {
        auto res = std::make_unique<server_http_res>();
        res->status = 403;
        res->data = safe_json_to_str({
            {"error", {
                {"message", "this feature is disabled"},
                {"type", "feature_disabled"},
            }}
        });
        return res;
    };

    if (params.cors_origins == "*" && params.api_keys.empty()) {
        SRV_WRN("%s", "security: no API key is set and CORS allows all origins (see https://github.com/ggml-org/llama.cpp/pull/25655)\n");
    }

    // tools can run shell commands: do not expose them to the network without auth
    const bool tools_enabled = !params.server_tools.empty() || !params.mcp_servers_config.empty() || !params.mcp_servers_json.empty() || params.ui_mcp_proxy;
    const bool loopback_only = std::all_of(params.hostnames.begin(), params.hostnames.end(), [](const std::string & h) {
        return string_ends_with(h, ".sock") || h == "localhost" || h == "::1" || h == "[::1]" || string_starts_with(h, "127.");
    });
    if (tools_enabled && !loopback_only && params.api_keys.empty() && !params.server_tools_allow_unauth) {
        SRV_ERR("%s", "security: server tools, MCP servers or MCP proxy are enabled on a non-loopback address without an API key\n");
        SRV_ERR("%s", "set --api-key, bind to 127.0.0.1, or pass --allow-unauthenticated-tools on a trusted network\n");
        return false;
    }

    std::vector<std::string> warn_names;
    if (role_type == SERVER_ROLE_ROUTER) {
        warn_names.push_back("router mode");
    }

    if (params.server_connect) {
        warn_names.push_back("peer-to-peer tunnel (llama-connect, experimental)");
    }

    // CORS proxy (EXPERIMENTAL, only used by Llama Chat for MCP)
    if (params.ui_mcp_proxy) {
        ctx_http.get ("/cors-proxy",      ex_wrapper(proxy_make_handler("GET",  params.ui_mcp_proxy_allow_private_urls)));
        ctx_http.post("/cors-proxy",      ex_wrapper(proxy_make_handler("POST", params.ui_mcp_proxy_allow_private_urls)));
        warn_names.push_back(params.ui_mcp_proxy_allow_private_urls
            ? "MCP proxy (experimental, local and private addresses allowed)"
            : "MCP proxy (experimental)");
    } else {
        ctx_http.get ("/cors-proxy",      ex_wrapper(res_403));
        ctx_http.post("/cors-proxy",      ex_wrapper(res_403));
    }

    try {
        mcp_mgr.start(params);
    } catch (const std::exception & e) {
        SRV_ERR("MCP starting failed: %s\n", e.what());
        return false;
    }

    if (!params.server_tools.empty() || !mcp_mgr.empty()) {
        try {
            tools.setup(params.server_tools, mcp_mgr, params.server_tools_runtime);
        } catch (const std::exception & e) {
            SRV_ERR("tools setup failed: %s\n", e.what());
            return false;
        }
        ctx_http.get ("/tools",           ex_wrapper(tools.handle_get));
        ctx_http.post("/tools",           ex_wrapper(tools.handle_post));
        if (!params.server_tools.empty()) {
            warn_names.push_back("server tools (experimental)");
        }
        if (!params.server_tools_runtime.empty()) {
            warn_names.push_back("tools runtime (experimental)");
        }
        if (!mcp_mgr.empty()) {
            warn_names.push_back("MCP servers (experimental)");
        }
    } else {
        ctx_http.get ("/tools",           ex_wrapper(res_403));
        ctx_http.post("/tools",           ex_wrapper(res_403));
    }

    if (!warn_names.empty()) {
        std::string features;
        for (const auto & name : warn_names) {
            if (!features.empty()) features += ", ";
            features += name;
        }
        SRV_WRN("security: %s enabled - do not expose to untrusted environments\n", features.c_str());
    }

    return true;
}

static void server_install_signal_handlers() {
#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__))
    struct sigaction sigint_action;
    sigint_action.sa_handler = signal_handler;
    sigemptyset (&sigint_action.sa_mask);
    sigint_action.sa_flags = 0;
    sigaction(SIGINT, &sigint_action, NULL);
    sigaction(SIGTERM, &sigint_action, NULL);
#elif defined (_WIN32)
    auto console_ctrl_handler = +[](DWORD ctrl_type) -> BOOL {
        return (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT) ? (signal_handler(SIGINT), true) : false;
    };
    SetConsoleCtrlHandler(reinterpret_cast<PHANDLER_ROUTINE>(console_ctrl_handler), true);
#endif
}

// once the HTTP server listens: log the addresses and spawn llama-connect if asked, so the port is
// bound and the child startup health check reaches us. the destructor of connect_proc stops it
static bool server_on_listening(server_http_context & ctx_http, const common_params & params, server_connect & connect_proc) {
    for (const auto & address : ctx_http.listening_addresses) {
        SRV_INF("listening on %s\n", address.c_str());
    }

    if (params.server_connect && !connect_proc.start(params, ctx_http.port)) {
        SRV_ERR("%s", "exiting due to llama-connect error\n");
        return false;
    }
    return true;
}

// throttled download progress, shared by the download worker and single-model mode
struct server_download_progress : public common_download_callback {
    // called under the lock, the files are downloaded in parallel threads
    std::function<void(const common_download_progress &)> on_progress;
    std::function<bool()> should_stop;
    // throttle each file on its own, a shared timer lets a small, fast file (e.g. a draft) starve the updates of the others
    std::mutex mutex;
    std::unordered_map<std::string, int64_t> last_progress_time;

    void notify(const common_download_progress & p) {
        std::lock_guard<std::mutex> lk(mutex);
        on_progress(p);
    }
    void on_start(const common_download_progress & p) override {
        notify(p);
    }
    void on_update(const common_download_progress & p) override {
        int64_t now = ggml_time_ms();
        // the first update of a file always passes, it carries the file's total size
        std::lock_guard<std::mutex> lk(mutex);
        auto it = last_progress_time.find(p.url);
        if (it != last_progress_time.end() && now - it->second < 100) {
            return;
        }
        last_progress_time[p.url] = now;
        on_progress(p);
    }
    void on_done(const common_download_progress & p, bool) override {
        notify(p);
    }
    bool is_cancelled() const override {
        return should_stop ? should_stop() : false;
    }
};

//
// download worker: a child of the router that pulls a model into the cache and reports the progress
//

static int server_run_download(common_params & params, server_role & role) {
    auto cancelled = std::make_shared<std::atomic<bool>>(false);

    // monitor stdin for cancellation command from the router
    std::thread signal_thread = role.setup([cancelled](int) {
        cancelled->store(true, std::memory_order_relaxed);
    });

    server_download_progress dl;
    dl.on_progress = [&role](const common_download_progress & p) {
        role.notify_to_router(server_state_to_str(SERVER_STATE_DOWNLOADING), {
            {"url", p.url},
            {"downloaded", p.downloaded},
            {"total", p.total},
        });
    };
    dl.should_stop = [cancelled]() {
        return cancelled->load(std::memory_order_relaxed);
    };

    bool ok = true;
    try {
        common_models_handler handler = common_models_handler_init(params, LLAMA_EXAMPLE_SERVER);
        common_models_handler_apply(handler, params, &dl);
    } catch (const std::exception & e) {
        auto model_name = params.model.get_name();
        SRV_ERR("download failed for model name=%s: %s\n", model_name.c_str(), e.what());
        ok = false;
    }

    role.notify_to_router(server_state_to_str(SERVER_STATE_DOWNLOADING), {
        {"result", ok ? "download_finished" : "download_failed"},
    });

    // router should send CMD_ROUTER_TO_CHILD_EXIT after receiving the result
    if (signal_thread.joinable()) {
        signal_thread.join();
    }

    SRV_INF("download completed %s\n", ok ? "successfully" : "with errors");
    return 0;
}

//
// measure worker: a child of the router, reports the memory a model needs without loading it
//

static int server_run_measure(common_params & params, server_role & role, common_models_handler & models_handler) {
    // the router sets --offline: only resolve the local path, never download
    try {
        common_models_handler_apply(models_handler, params);
    } catch (const std::exception & e) {
        SRV_ERR("failed to resolve model: %s\n", e.what());
        return 1;
    }

    const std::string model_name = params.model.get_name();

    // TODO: mmproj is not in llama_get_memory_breakdown, a multimodal model is underestimated
    json payload;
    try {
        common_memory_reports m = common_measure_memory(params);
        payload = {
            {"result",      "measured"},
            {"n_ctx_train", m.n_ctx_train},
            {"min",         server_model_memory(m.n_ctx_min, m.info_min).to_json()},
            {"max",         server_model_memory(m.n_ctx_max, m.info_max).to_json()},
        };
        SRV_INF("memory measured for model name=%s at n_ctx=%u (min) and n_ctx=%u (max)\n",
            model_name.c_str(), m.n_ctx_min, m.n_ctx_max);
    } catch (const std::exception & e) {
        SRV_ERR("failed to measure memory for model name=%s: %s\n", model_name.c_str(), e.what());
        payload = {
            {"result", "failed"},
            {"error",  e.what()},
        };
    }

    role.notify_to_router(server_state_to_str(SERVER_STATE_MEASURING), payload);
    return 0;
}

//
// router
//

static int server_run_router(common_params & params, int argc, char ** argv, const server_run_opts & opts) {
    SRV_INF("%s", "starting server in router mode. models will be automatically loaded on-demand\n");

    // note: this is guaranteed to out-live ctx_http and tools
    server_mcp mcp_mgr;

    // the router loads no model, its context stays empty; the routes it does not proxy still need one
    server_context ctx_server;
    server_routes  routes(params, ctx_server);
    server_tools   tools;

    server_http_context ctx_http;
    if (!ctx_http.init(params)) {
        SRV_ERR("%s", "failed to initialize HTTP server\n");
        return 1;
    }

    // setup server instances manager
    std::optional<server_models_routes> models_routes;
    try {
        models_routes.emplace(params, argc, argv);
    } catch (const std::exception & e) {
        SRV_ERR("failed to initialize router models: %s\n", e.what());
        return 1;
    }

    // proxy handlers
    // note: routes.get_health stays the same
    routes.get_metrics                 = models_routes->proxy_get;
    routes.post_props                  = models_routes->proxy_post;
    routes.post_completions            = models_routes->proxy_post;
    routes.post_completions_oai        = models_routes->proxy_post;
    routes.post_chat_completions       = models_routes->proxy_post;
    routes.post_control                = models_routes->proxy_post;
    routes.post_responses_oai          = models_routes->proxy_post;
    routes.post_transcriptions_oai     = models_routes->proxy_post;
    routes.post_tts                    = models_routes->proxy_post;
    routes.post_speech_oai             = models_routes->proxy_post;
    routes.ws_realtime                 = models_routes->proxy_ws;
    routes.post_anthropic_messages     = models_routes->proxy_post;
    routes.post_anthropic_count_tokens = models_routes->proxy_post;
    routes.post_infill                 = models_routes->proxy_post;
    routes.post_embeddings             = models_routes->proxy_post;
    routes.post_embeddings_oai         = models_routes->proxy_post;
    routes.post_rerank                 = models_routes->proxy_post;
    routes.post_systemone              = models_routes->proxy_post;
    routes.post_tokenize               = models_routes->proxy_post;
    routes.post_detokenize             = models_routes->proxy_post;
    routes.post_apply_template         = models_routes->proxy_post;
    routes.post_chat_completions_tok   = models_routes->proxy_post;
    routes.post_responses_tok_oai      = models_routes->proxy_post;
    routes.get_lora_adapters           = models_routes->proxy_get;
    routes.post_lora_adapters          = models_routes->proxy_post;
    routes.get_slots                   = models_routes->proxy_get;
    routes.post_slots                  = models_routes->proxy_post;

    // custom routes for router
    routes.get_props                   = models_routes->get_router_props;
    routes.get_models                  = models_routes->get_router_models;

    ctx_http.post("/models",               ex_wrapper(models_routes->post_router_models));
    ctx_http.post("/models/load",          ex_wrapper(models_routes->post_router_models_load));
    ctx_http.post("/models/unload",        ex_wrapper(models_routes->post_router_models_unload));
    ctx_http.get ("/models/sse",           ex_wrapper(models_routes->get_router_models_sse));
    ctx_http.del ("/models",               ex_wrapper(models_routes->del_router_models));

    server_register_routes(ctx_http, routes);
    server_register_stream_routes(ctx_http,
        models_routes->router_stream_get,
        models_routes->router_streams_lookup,
        models_routes->router_stream_delete);

    if (!server_setup_features(ctx_http, params, mcp_mgr, tools, SERVER_ROLE_ROUTER)) {
        return 1;
    }

    auto clean_up = [&models_routes, &mcp_mgr]() {
        SRV_INF("%s: cleaning up before exit...\n", __func__);
        // stop the session GC first, it finalizes live sessions and wakes pending readers
        server_stream_session_manager_stop();
        if (models_routes.has_value()) {
            models_routes->stopping.store(true); // maybe redundant, but just to be safe
            models_routes->models.unload_all();
        }
        mcp_mgr.shutdown();
        llama_backend_free();
    };

    if (!ctx_http.start()) {
        clean_up();
        SRV_ERR("%s", "exiting due to HTTP server error\n");
        return 1;
    }
    ctx_http.is_ready.store(true);

    shutdown_handler = [&](int) {
        if (models_routes.has_value()) {
            // important to disconnect any SSE clients
            models_routes->stopping.store(true);
        }
        mcp_mgr.shutdown();
        ctx_http.stop();
    };

    try {
        models_routes->models.load_startup_models();
    } catch (const std::exception & e) {
        SRV_ERR("failed to load models on startup: %s\n", e.what());
        ctx_http.stop();
        ctx_http.join();
        clean_up();
        return 1;
    }

    if (opts.install_signal_handlers) {
        server_install_signal_handlers();
    }

    server_connect connect_proc;
    if (!server_on_listening(ctx_http, params, connect_proc)) {
        ctx_http.stop();
        ctx_http.join();
        clean_up();
        return 1;
    }

    if (!params.models_preset_hf.empty()) {
        SRV_WRN(      "NOTE: using preset.ini from HF repo '%s'\n", params.models_preset_hf.c_str());
        SRV_WRN("%s", "      please only use presets that you can trust! Unknown presets may be unsafe\n");
    }

    ctx_http.join(); // keep the main thread alive

    // when the HTTP server stops, clean up and exit
    clean_up();

    return 0;
}

//
// instance
//

static int server_run_instance(common_params & params, server_role & role, common_models_handler & models_handler, const server_run_opts & opts) {
    // a router child reports its state to the router, a single-model server to its own /models/sse clients
    const bool managed = role.is_managed_by_router();
    const std::string model_name = server_get_model_name(params);
    server_models_sse sse(/* replay_last */ true);
    std::atomic<bool> sse_stopping = false;

    auto notify = [&](const std::string & event, const json & data = nullptr) {
        if (!managed) {
            sse.notify(event, model_name, data);
        }
    };
    auto notify_status = [&](server_model_status status, json data = json::object()) {
        data["status"] = server_model_status_to_string(status);
        notify("status_change", data);
    };

    // note: this is guaranteed to out-live ctx_http and tools
    server_mcp mcp_mgr;

    // struct that contains llama context and inference
    server_context ctx_server;
    server_routes  routes(params, ctx_server);
    server_tools   tools;

    server_http_context ctx_http;
    if (!ctx_http.init(params)) {
        SRV_ERR("%s", "failed to initialize HTTP server\n");
        return 1;
    }

    server_register_routes(ctx_http, routes);
    server_register_stream_routes(ctx_http,
        server_stream_make_get_handler(),
        server_stream_make_lookup_handler(),
        server_stream_make_delete_handler());
    if (!managed) {
        ctx_http.get("/models/sse", ex_wrapper(sse.make_handler([&sse_stopping]() {
            return sse_stopping.load(std::memory_order_relaxed);
        })));
    }

    if (!server_setup_features(ctx_http, params, mcp_mgr, tools, SERVER_ROLE_INSTANCE)) {
        return 1;
    }

    // setup clean up function, to be called before exit
    auto clean_up = [&ctx_http, &ctx_server, &mcp_mgr, &sse_stopping]() {
        SRV_INF("%s: cleaning up before exit...\n", __func__);
        // stop the session GC first, it finalizes live sessions and wakes pending readers
        server_stream_session_manager_stop();
        sse_stopping.store(true); // disconnect the SSE clients
        ctx_http.stop();
        ctx_server.terminate();
        mcp_mgr.shutdown();
        llama_backend_free();
    };

    // start the HTTP server before downloading and loading the model to be able to serve /health and /models/sse requests
    if (!ctx_http.start()) {
        clean_up();
        SRV_ERR("%s", "exiting due to HTTP server error\n");
        return 1;
    }

    // -hf / docker: download if needed and resolve the local path. a child resolves what the router downloaded
    if (opts.resolve_model) {
        json progress = json::object(); // url -> {done, total}, the same shape as the router sends
        server_download_progress dl;
        dl.on_progress = [&](const common_download_progress & p) {
            if (p.total == 0) {
                return; // not started yet, or found in the cache
            }
            progress[p.url] = {
                {"done",  p.downloaded},
                {"total", p.total},
            };
            notify("download_progress", {{"progress", progress}});
        };
        try {
            common_models_handler_apply(models_handler, params, managed ? nullptr : &dl);
            if (!progress.empty()) {
                notify("download_finished");
            }
        } catch (const std::exception & e) {
            SRV_ERR("failed to download model: %s\n", e.what());
            notify("download_failed");
            notify_status(SERVER_MODEL_STATUS_UNLOADED, {{"exit_code", 1}});
            clean_up();
            ctx_http.join();
            return 1;
        }
    }

    // setup communication child --> router, or to the SSE clients
    ctx_server.set_state_callback([&](server_state state, json payload) {
        if (managed) {
            role.notify_to_router(server_state_to_str(state), payload);
            return;
        }
        switch (state) {
            case SERVER_STATE_LOADING:  notify_status(SERVER_MODEL_STATUS_LOADING, {{"progress", payload}}); break;
            case SERVER_STATE_READY:    notify_status(SERVER_MODEL_STATUS_LOADED);                           break; // wakeup from sleeping
            case SERVER_STATE_SLEEPING: notify_status(SERVER_MODEL_STATUS_SLEEPING);                         break;
            default:                                                                                         break;
        }
    });

    notify_status(SERVER_MODEL_STATUS_LOADING);

    if (!ctx_server.load_model(params)) {
        notify_status(SERVER_MODEL_STATUS_UNLOADED, {{"exit_code", 1}});
        clean_up();
        ctx_http.join();
        SRV_ERR("%s", "exiting due to model loading error\n");
        return 1;
    }

    routes.update_meta(ctx_server);
    ctx_http.is_ready.store(true);

    SRV_INF("%s", "model loaded\n");

    json info = routes.get_model_info();
    json memory;
    if (const auto * ll_ctx = ctx_server.get_llama_context()) {
        memory = server_model_memory(llama_n_ctx(ll_ctx), common_memory_breakdown_rows(ll_ctx)).to_json();
    }

    {
        json data = {{"info", info}};
        if (!memory.is_null()) {
            data["memory"] = memory;
        }
        notify_status(SERVER_MODEL_STATUS_LOADED, data);
    }

    shutdown_handler = [&](int) {
        sse_stopping.store(true);
        mcp_mgr.shutdown();
        // this will unblock start_loop()
        ctx_server.terminate();
    };

    if (opts.install_signal_handlers) {
        server_install_signal_handlers();
    }

    server_connect connect_proc;
    if (!server_on_listening(ctx_http, params, connect_proc)) {
        ctx_http.stop();
        ctx_http.join();
        clean_up();
        return 1;
    }

    // optionally, notify router server that this instance is ready
    std::thread monitor_thread;
    if (managed) {
        monitor_thread = role.setup(shutdown_handler);
        // the router tracks device memory from these reports
        if (!memory.is_null()) {
            info["memory"] = memory;
        }
        role.notify_to_router(server_state_to_str(SERVER_STATE_READY), info);
    }

    // this call blocks the main thread until queue_tasks.terminate() is called
    ctx_server.start_loop();

    clean_up();
    ctx_http.join();
    if (monitor_thread.joinable()) {
        monitor_thread.join();
    }

    auto * ll_ctx = ctx_server.get_llama_context();
    if (ll_ctx != nullptr) {
        common_memory_breakdown_print(ll_ctx);
    }

    return 0;
}

//
// entry points
//

static int server_run(common_params & params, int argc, char ** argv, server_role & role, const server_run_opts & opts) {
    common_models_handler models_handler;

    // -hf may name a preset repo, which makes this a router: settle that before deciding the role
    if (opts.resolve_model && !params.model.hf_repo.empty()) {
        try {
            models_handler = common_models_handler_init(params, LLAMA_EXAMPLE_SERVER);
            if (common_models_handler_is_preset_repo(models_handler)) {
                // apply the preset and start the server in router mode
                common_models_handler_apply(models_handler, params);
            }
        } catch (const std::exception & e) {
            SRV_ERR("failed to fetch model metadata: %s\n", e.what());
            return 1;
        }
    }

    const server_role_type role_type = server_role_detect(params, role);

    // only an instance loads a model; the others must not touch the GPU, so skip the
    // device enumeration for them and the CUDA primary context stays uncreated
    common_params_print_info(params, role_type == SERVER_ROLE_INSTANCE);

    if (!server_prepare_params(params, role_type)) {
        return 1;
    }

    switch (role_type) {
        case SERVER_ROLE_DOWNLOAD: return server_run_download(params, role);
        case SERVER_ROLE_MEASURE:  return server_run_measure(params, role, models_handler);
        case SERVER_ROLE_ROUTER:   return server_run_router(params, argc, argv, opts);
        case SERVER_ROLE_INSTANCE: return server_run_instance(params, role, models_handler, opts);
    }

    GGML_ABORT("invalid server role");
}

// Lamina's own engine for Qwen3.5 / 3.6 / 3.8 (third_party/lamina): when its server is built beside this program, a Qwen model
// file is served by it, with the options that mean the same there; this process is replaced. Without -DLLAMA_LAMINA_ENGINE=ON
// there is no lamina-server and nothing changes. --engine llama keeps llama.cpp's engine.
static std::string server_exe_dir(const char * argv0) {
    std::error_code ec;
#if !defined(_WIN32)
    const auto self = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (!ec) {
        return self.parent_path().string();
    }
#endif
    return std::filesystem::absolute(argv0, ec).parent_path().string();
}

static std::string server_model_arch(const std::string & path) {
    struct gguf_init_params gp = { /* .no_alloc = */ true, /* .ctx = */ nullptr };
    gguf_context * g = gguf_init_from_file(path.c_str(), gp);
    if (!g) {
        return "";
    }
    std::string arch;
    const int64_t id = gguf_find_key(g, "general.architecture");
    if (id >= 0 && gguf_get_kv_type(g, id) == GGUF_TYPE_STRING) {
        arch = gguf_get_val_str(g, id);
    }
    gguf_free(g);
    return arch;
}

// returns only if llama.cpp's engine is to serve (or on an error, after saying so)
static void server_maybe_exec_lamina(const common_params & params, char ** argv) {
    if (params.engine == "llama") {
        return;
    }
    const bool forced = params.engine == "lamina";

    std::error_code ec;
    std::string exe = params.lamina_server;
    if (exe.empty()) {
        exe = (std::filesystem::path(server_exe_dir(argv[0])) / "lamina-server").string();
    }
    if (!std::filesystem::exists(exe, ec)) {
        if (forced) {
            SRV_ERR("--engine lamina: %s does not exist (build with -DLLAMA_LAMINA_ENGINE=ON, or name it with --lamina-server)\n", exe.c_str());
            exit(1);
        }
        return;
    }

    const std::string & model = params.model.path;
    const std::string arch = model.empty() ? "" : server_model_arch(model);
    if (arch != "qwen35" && arch != "qwen35moe" && arch != "qwen4exp") { // Qwen3.5 / 3.6 / 3.8, and Qwen3.8-Flash-Next
        if (forced) {
            SRV_ERR("--engine lamina: '%s' is not a Qwen3.5 / 3.6 / 3.8 / Flash-Next model file (architecture '%s'; a -hf model must be downloaded first)\n", model.c_str(), arch.c_str());
            exit(1);
        }
        return;
    }

    // The options of llama.cpp are given to Lamina's engine as the options it has for them (a table of their names). An option it has
    // no equivalent for, or does by itself, is dropped.
    struct remap_t { std::vector<const char *> names; const char * to; int nargs; };
    static const std::vector<remap_t> remaps = {
        { { "-m", "--model" },                            "--model",                    1 },
        { { "--host" },                                   "--host",                     1 },
        { { "--port" },                                   "--port",                     1 },
        { { "--api-key" },                                "--api-key",                  1 },
        { { "-mm", "--mmproj" },                          "--mmproj",                   1 },
        { { "--no-mmproj" },                              "--no-mmproj",                0 },
        { { "--no-mmproj-offload" },                      "--no-vision-gpu",            0 },
        { { "--image-min-tokens" },                       "--vision-min-tokens",        1 },
        { { "--image-max-tokens" },                       "--vision-max-tokens",        1 },
        { { "-np", "--parallel" },                        "--parallel",                 1 },
        { { "-c", "--ctx-size" },                         "--max-context",              1 },
        { { "-ub", "--ubatch-size" },                     "--prefill",                  1 },
        { { "--temp", "--temperature" },                  "--temperature",              1 },
        { { "--top-p" },                                  "--top-p",                    1 },
        { { "--top-k" },                                  "--top-k",                    1 },
        { { "--min-p" },                                  "--min-p",                    1 },
        { { "--presence-penalty" },                       "--presence-penalty",         1 },
        { { "--frequency-penalty" },                      "--frequency-penalty",        1 },
        { { "--repeat-penalty" },                         "--repetition-penalty",       1 },
        { { "--repeat-last-n" },                          "--penalty-last-n",           1 },
        { { "-a", "--alias" },                            "--aliases",                  1 },
        { { "--chat-template-file" },                     "--chat-template-file",       1 },
        { { "--reasoning-budget" },                       "--reasoning-budget-tokens",  1 },
        { { "--log-file" },                               "--log",                      1 },
        { { "--offline" },                                "--offline",                  0 },
        { { "--cors-origins" },                           "--cors-origins",             1 },
        { { "--sleep-idle-seconds" },                     "--idle-unload-s",            1 },
        { { "--no-warmup" },                              "--no-warmup",                0 },
        { { "--lora" },                                   "--lora",                     1 },
        { { "--lora-scaled" },                            "--lora-scaled",              1 },
        { { "--spec-draft-n-max", "--draft-max", "--draft", "--draft-n" }, "--drafts-per-step", 1 },
        { { "--spec-draft-p-min", "--draft-p-min" },      "--spec-min-p",               1 },
        { { "--spec-draft-vocab", "--draft-vocab" },      "--draft-vocab",              1 },
        { { "-ctxcp", "--ctx-checkpoints", "--swa-checkpoints" }, "--prompt-cache",     1 },
        { { "-cram", "--cache-ram" },                     "--conversation-cache-mib",   1 },
        { { "--cache-disk-dir" },                         "--conversation-spill-dir",   1 },
        { { "--cache-disk-mib" },                         "--conversation-spill-mib",   1 },
        { { "--repeat-stop-tokens" },                     "--repeat-stop-tokens",       1 },
        { { "--prompt-split" },                           "--prompt-split",             1 },
        { { "--prompt-split-from" },                      "--prompt-split-from",        1 },
        { { "--prompt-tiers" },                           "--prompt-tiers",             1 },
    };
    // no equivalent needed (Lamina's engine always does it), or the launcher's own
    static const std::vector<remap_t> ignored = {
        { { "--engine", "--lamina-server" }, "", 1 },
        { { "--lamina-defaults", "--no-lamina-defaults", "--jinja", "--no-webui", "--no-ui", "--webui", "--ui", "--props" }, "", 0 },
    };

    std::vector<std::string> args = { exe };
    bool has_model = false, has_host = false, has_port = false, has_keys = false;
    std::string n_threads, n_threads_batch; // -t, -tb
    std::string type_k, type_v;             // -ctk, -ctv

    for (int i = 1; argv[i] != nullptr; ++i) {
        std::string a = argv[i];
        if (a.compare(0, 2, "--") == 0) {
            std::replace(a.begin(), a.end(), '_', '-');
        }
        if (a.size() < 2 || a[0] != '-' || !params.arg_is_set(a)) {
            continue; // a value, taken with its option
        }

        auto value = [&](int n) {
            std::vector<std::string> v;
            for (int k = 1; k <= n; ++k) {
                if (argv[i + k] == nullptr) {
                    break;
                }
                v.push_back(argv[i + k]);
            }
            i += (int) v.size();
            return v;
        };

        bool done = false;
        for (const auto & r : ignored) {
            for (const char * n : r.names) {
                if (a == n) {
                    value(r.nargs);
                    done = true;
                }
            }
        }
        if (done) {
            continue;
        }

        for (const auto & r : remaps) {
            for (const char * n : r.names) {
                if (a != n) {
                    continue;
                }
                const auto v = value(r.nargs);
                args.push_back(r.to);
                args.insert(args.end(), v.begin(), v.end());
                has_model = has_model || std::string(r.to) == "--model";
                has_host  = has_host  || std::string(r.to) == "--host";
                has_port  = has_port  || std::string(r.to) == "--port";
                has_keys  = has_keys  || std::string(r.to) == "--api-key";
                done = true;
            }
        }
        if (done) {
            continue;
        }

        // the options that need more than a new name; the values that have no equivalent are dropped with their option
        if (a == "-ctk" || a == "--cache-type-k" || a == "-ctv" || a == "--cache-type-v") {
            const auto v = value(1);
            const std::string t = v.empty() ? "" : v[0];
            (a == "-ctk" || a == "--cache-type-k" ? type_k : type_v) = t;
        } else if (a == "-t" || a == "--threads") {
            const auto v = value(1);
            n_threads = v.empty() ? "" : v[0];
        } else if (a == "-tb" || a == "--threads-batch") {
            const auto v = value(1);
            n_threads_batch = v.empty() ? "" : v[0];
        } else if (a == "-s" || a == "--seed") {
            // llama.cpp's -1 is a random seed, which is Lamina's without a seed (it takes positive integers only)
            const auto v = value(1);
            if (!v.empty() && std::atoll(v[0].c_str()) > 0) {
                args.push_back("--seed");
                args.push_back(v[0]);
            }
        } else if (a == "--spec-type") {
            // a list: none is no drafts, the file's own MTP block is what the engine drafts with, the others have no equivalent
            const auto v = value(1);
            if (!v.empty() && v[0] == "none") {
                args.push_back("--drafts-per-step");
                args.push_back("0");
            }
        }
        // any other option has no equivalent in Lamina's engine, or the engine does it by itself (the web app, the
        // placement over the GPUs, the logging, the flash attention): dropped, its value is skipped by the loop
    }

    // Qwen3.8-Flash-Next's engine (qwen4exp) has other options than Qwen3.6's and Qwen3.8-27B's (docs/PARAMETERS.md of Lamina): a step of
    // up to T tokens (--spec T) for the drafts a step has (--drafts-per-step N: T = N + 1, 2 to 8), an 8-bit KV cache named int8; it has
    // no batch slots, LoRA adapters or draft vocabulary, whose options go
    if (arch == "qwen4exp") {
        std::vector<std::string> out;
        for (size_t i = 0; i < args.size(); ++i) {
            const std::string & a = args[i];
            const std::string v = i + 1 < args.size() ? args[i + 1] : "";
            if (a == "--drafts-per-step") {
                const int t = std::atoi(v.c_str()) + 1;
                if (t >= 2 && t <= 8) {
                    out.push_back("--spec");
                    out.push_back(std::to_string(t));
                }
                ++i;
            } else if (a == "--draft-vocab" || a == "--parallel" || a == "--lora" || a == "--lora-scaled") {
                ++i;
            } else {
                out.push_back(a);
            }
        }
        args = std::move(out);
    }

    // The GPUs (--device, with --main-gpu): Lamina's --gpu again for each, the first runs the model, the others hold experts or layers. Each is named by
    // its PCI bus id, which is the same card in both programs whatever order the CUDA runtime or nvidia-smi numbers them in.
    if (params.arg_is_set("--device") || params.arg_is_set("-dev")) {
        std::vector<std::string> ids;
        for (auto * dev : params.devices) {
            if (dev == nullptr || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
                continue;
            }
            ggml_backend_dev_props props;
            ggml_backend_dev_get_props(dev, &props);
            if (props.device_id != nullptr && props.device_id[0] != '\0') {
                ids.push_back(props.device_id);
            }
        }
        if (!ids.empty()) {
            const size_t main = (size_t) params.main_gpu < ids.size() ? (size_t) params.main_gpu : 0;
            args.push_back("--gpu");
            args.push_back(ids[main]);
            for (size_t i = 0; i < ids.size(); ++i) {
                if (i != main) {
                    args.push_back("--gpu");
                    args.push_back(ids[i]);
                }
            }
        }
    }

    // Two-stage prompts on by default for Flash-Next's engine when two or more GPUs are named (--device): the first tier runs the layers from L on
    // while the main GPU reads the next chunk. Lamina's measured layer is 26 of 48; the same share of this model's layers (--prompt-split names
    // another, --prompt-split 0 would be no split, which the engine does not take: leave it out with --prompt-split-from only)
    if (arch == "qwen4exp") {
        size_t n_gpu_args = 0;
        bool has_split = false;
        for (const auto & a : args) {
            n_gpu_args += a == "--gpu";
            has_split = has_split || a == "--prompt-split";
        }
        if (n_gpu_args >= 2 && !has_split) {
            struct gguf_init_params gp = { /* .no_alloc = */ true, /* .ctx = */ nullptr };
            gguf_context * g = gguf_init_from_file(model.c_str(), gp);
            int64_t n_layer = 0;
            if (g) {
                const int64_t id = gguf_find_key(g, "qwen4exp.block_count");
                if (id >= 0 && gguf_get_kv_type(g, id) == GGUF_TYPE_UINT32) {
                    n_layer = gguf_get_val_u32(g, id);
                }
                gguf_free(g);
            }
            if (n_layer >= 4) {
                const int64_t l = std::clamp<int64_t>((n_layer*26 + 24)/48, 1, n_layer - 1);
                args.push_back("--prompt-split");
                args.push_back(std::to_string(l));
            }
        }
    }

    // two-stage prompts are Flash-Next's engine's (--prompt-split, --prompt-split-from, --prompt-tiers); the other engine has none
    if (arch != "qwen4exp") {
        std::vector<std::string> out;
        for (size_t i = 0; i < args.size(); ++i) {
            if (args[i] == "--prompt-split" || args[i] == "--prompt-split-from" || args[i] == "--prompt-tiers") {
                ++i;
            } else {
                out.push_back(args[i]);
            }
        }
        args = std::move(out);
    }

    // the CPU threads: Lamina's CPU workers (the experts the GPUs do not hold) are its pool; -t, else -tb, is their number
    {
        const std::string & n = !n_threads.empty() ? n_threads : n_threads_batch;
        if (!n.empty() && std::atoi(n.c_str()) > 0) {
            args.push_back("--pool-workers");
            args.push_back(n);
        }
    }

    // The CPUs the engine may use (--cpu-range, --cpu-mask and their batch forms): the process is limited to them before it is
    // replaced, and the limit is inherited by every thread of the engine. Lamina's pool takes its cores from the CPUs its process
    // may run on, and its other threads (the host's, the CUDA driver's, the auxiliary ones) stay in the same set, so no other CPU
    // is touched. --cpu-strict, --prio and --poll need nothing more: the set is a limit, not a hint.
    {
        const common_cpu_params & cp = params.cpuparams.mask_valid ? params.cpuparams : params.cpuparams_batch;
        if (cp.mask_valid) {
            int n_cpus = 0;
            std::string list;
            for (int i = 0; i < GGML_MAX_N_THREADS; ++i) {
                if (cp.cpumask[i]) {
                    ++n_cpus;
                    list += (list.empty() ? "" : ",") + std::to_string(i);
                }
            }
            if (n_cpus > 0) {
                bool ok = false;
#if defined(_WIN32)
                DWORD_PTR mask = 0;
                for (int i = 0; i < 64; ++i) {
                    if (cp.cpumask[i]) {
                        mask |= (DWORD_PTR) 1 << i;
                    }
                }
                ok = mask != 0 && SetProcessAffinityMask(GetCurrentProcess(), mask) != 0;
#else
                cpu_set_t set;
                CPU_ZERO(&set);
                for (int i = 0; i < GGML_MAX_N_THREADS && i < CPU_SETSIZE; ++i) {
                    if (cp.cpumask[i]) {
                        CPU_SET(i, &set);
                    }
                }
                ok = sched_setaffinity(0, sizeof(set), &set) == 0;
#endif
                if (!ok) {
                    // the CPUs are not to be touched: no start on the whole machine instead
                    fprintf(stderr, "error: cannot limit the process to the CPUs %s (--cpu-range / --cpu-mask): %s\n", list.c_str(), strerror(errno));
                    exit(1);
                }
                SRV_INF("the engine is limited to %d CPUs: %s\n", n_cpus, list.c_str());
            }
        }
    }

    // The KV cache: Lamina's --kv names a format for both. f16, and q8_0 (Flash-Next: int8); Flash-Next also has 8-bit keys with 4-bit values
    // (k8v4: -ctk q8_0 -ctv q4_0) and 4 bits (q4_0). One of -ctk and -ctv alone is taken for both; a pair with no format is dropped.
    {
        std::string k = type_k.empty() ? type_v : type_k;
        std::string v = type_v.empty() ? type_k : type_v;
        const bool flash = arch == "qwen4exp";
        std::string kv;
        if (k == "f16" && v == "f16") {
            kv = "fp16";
        } else if (k == "q8_0" && v == "q8_0") {
            kv = flash ? "int8" : "q8_0";
        } else if (flash && k == "q8_0" && v == "q4_0") {
            kv = "k8v4";
        } else if (flash && k == "q4_0" && v == "q4_0") {
            kv = "q4_0";
        }
        if (!kv.empty()) {
            args.push_back("--kv");
            args.push_back(kv);
        }
    }

    // what the command line left to the environment or to the defaults
    if (!has_model) {
        args.push_back("--model");
        args.push_back(model);
    }
    if (!has_host) {
        args.push_back("--host");
        args.push_back(params.hostnames.empty() ? "127.0.0.1" : params.hostnames.front());
    }
    if (!has_port) {
        args.push_back("--port");
        args.push_back(std::to_string(params.port));
    }
    if (!has_keys && !params.api_keys.empty()) {
        std::string keys;
        for (const auto & k : params.api_keys) {
            keys += (keys.empty() ? "" : ",") + k;
        }
        args.push_back("--api-key");
        args.push_back(keys);
    }

    SRV_INF("serving %s (%s) with Lamina's engine: %s\n", model.c_str(), arch.c_str(), exe.c_str());

    std::vector<char *> cargs;
    for (auto & a : args) {
        cargs.push_back(a.data());
    }
    cargs.push_back(nullptr);
#if defined(_WIN32)
    _execv(exe.c_str(), cargs.data());
#else
    execv(exe.c_str(), cargs.data());
#endif
    SRV_ERR("failed to start %s: %s\n", exe.c_str(), strerror(errno));
    if (forced) {
        exit(1);
    }
}

int llama_server(int argc, char ** argv) {
    server_role role;

    std::setlocale(LC_NUMERIC, "C");

#ifndef _WIN32
    // Ignore SIGPIPE so the server does not crash if a child (MCP server, tools runtime) exits while we are writing to its stdin
    signal(SIGPIPE, SIG_IGN);
#endif

    // own arguments required by this example
    common_params params;

    common_init();

    // start the stream session manager GC right after common init, before any HTTP route can
    // touch it. lifecycle is symmetric, stop_gc() runs in clean_up() before backend free
    server_stream_session_manager_start();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SERVER)) {
        return 1;
    }

    server_maybe_exec_lamina(params, argv);

    SRV_INF("%s", "initializing ...\n");

    llama_backend_init();
    llama_numa_init(params.numa);

    const int result = server_run(params, argc, argv, role, server_run_opts{});
    common_log_flush(common_log_main());
    return result;
}

int llama_server(common_params & params, int argc, char ** argv) {
    // embedded in llama-cli: it handles the signals, and the model is resolved already
    server_run_opts opts;
    opts.install_signal_handlers = false;
    opts.resolve_model           = false;

    server_role role;
    return server_run(params, argc, argv, role, opts);
}
