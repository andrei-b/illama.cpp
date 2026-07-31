#pragma once

#include "server-http.h"

#include <nlohmann/json_fwd.hpp>

#include <cstdint>
#include <functional>
#include <string>

// A process-wide, bounded telemetry stream. Publishing never waits for a
// client, and old events are discarded when the ring is full.
void server_visualizer_set_enabled(bool enabled);
bool server_visualizer_enabled();
void server_visualizer_publish(const std::string & type, const nlohmann::ordered_json & payload);

server_http_res_ptr server_visualizer_dashboard(const server_http_req & req);
server_http_res_ptr server_visualizer_events(const server_http_req & req);

