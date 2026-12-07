#include "serve/agent_adapter.h"

#include <nlohmann/json.hpp>

#include <iostream>
#include <stdexcept>

namespace {

using Json = nlohmann::ordered_json;
using kvmem::AgentAdapterMode;
constexpr std::string_view workbuddy = "CLI/2.176.0 WorkBuddy/2.176.0";

void require(bool result, const char* message) {
    if (!result) throw std::runtime_error(message);
}

void check_detection() {
    require(kvmem::is_workbuddy_user_agent(workbuddy), "WorkBuddy product detection");
    require(kvmem::is_workbuddy_user_agent("CLI/2.176.0 (comment) WorkBuddy/2.176.0"),
            "WorkBuddy product after a comment");
    for (const auto* user_agent : {"", "OtherWorkBuddy/1.0", "curl/8.0", "CLI/2.176.0 WorkBuddy/",
                                  "CLI/2.176.0 (like WorkBuddy/2.176.0)",
                                  "CLI/2.176.0 (nested (product WorkBuddy/2.176.0) comment)",
                                  R"(CLI/2.176.0 (escaped \) WorkBuddy/2.176.0))",
                                  "CLI/2.176.0 WorkBuddy/2.176.0)"}) {
        require(!kvmem::is_workbuddy_user_agent(user_agent), "unrelated User-Agent matched");
    }
    require(kvmem::parse_agent_adapter_mode("auto") == AgentAdapterMode::Automatic, "automatic mode");
    require(kvmem::parse_agent_adapter_mode("off") == AgentAdapterMode::Off, "off mode");
    require(kvmem::parse_agent_adapter_mode("workbuddy") == AgentAdapterMode::WorkBuddy, "explicit mode");
    require(!kvmem::parse_agent_adapter_mode("other"), "unknown mode accepted");
}

void check_request() {
    const Json input = Json::parse(R"({
      "messages":[{"role":"system","content":"Project rules"},{"role":"user","content":"Edit a file"}],
      "tool_choice":{"type":"function","function":{"name":"Write"}},
      "tools":[
        {"type":"function","function":{"name":"Write","description":"Original Write notes","strict":true,
          "parameters":{"type":"object","description":"Root notes","additionalProperties":false,
            "properties":{"file_path":{"type":"string","description":"Absolute file path","minLength":1},
              "content":{"type":"string","description":"Complete replacement"},
              "description":{"type":"object","description":"A field named description",
                "default":{"description":"Default literal"},
                "enum":[{"description":"An enum literal"}],
                "properties":{"description":{"const":{"description":"A constant literal"}}}}},
            "required":["file_path","content"]}}},
        {"type":"function","function":{"name":"UnknownMcpTool","description":"Keep these notes",
          "parameters":{"description":"Keep this parameter annotation"}}},
        {"type":"function","function":{"name":"ToolSearch",
          "description":"Lookup instructions\n<available_deferred_tools>\nnamespace__one: First\nnamespace__two: Second\n</available_deferred_tools>\n"}},
        {"type":"function","function":{"name":"Skill",
          "description":"Skill instructions\n<available_skills>\n- workbuddy-pptx\n</available_skills>"}},
        {"type":"function","function":{"name":"Agent",
          "description":"Delegation instructions\n<avaliable_subagents>\n- general-purpose\n</avaliable_subagents>"}}
      ]
    })");

    Json request = input;
    kvmem::adapt_agent_tools(request, "curl/8.0");
    require(request == input, "automatic mode must leave other clients alone");
    kvmem::adapt_agent_tools(request, workbuddy, AgentAdapterMode::Off);
    require(request == input, "off mode must leave WorkBuddy alone");
    kvmem::adapt_agent_tools(request, workbuddy);
    require(request["messages"] == input["messages"] && request["tool_choice"] == input["tool_choice"],
            "conversation and tool choice must survive adaptation");
    require(request["tools"].size() == input["tools"].size(), "tool count changed");
    require(request["tools"][1] == input["tools"][1], "unknown tool changed");

    auto expected = input["tools"][0]["function"];
    auto& schema = expected["parameters"];
    schema.erase("description");
    schema["properties"]["file_path"].erase("description");
    schema["properties"]["content"].erase("description");
    schema["properties"]["description"].erase("description");
    const auto& rewritten = request["tools"][0]["function"];
    const auto write_summary = rewritten["description"].get<std::string>();
    require(write_summary.find("Read existing files first") != std::string::npos,
            "Write must retain its read-before-overwrite instruction");
    expected["description"] = write_summary;
    require(rewritten == expected, "only Write annotations should change");

    for (int i = 2; i < 5; ++i) {
        const auto old_description = input["tools"][i]["function"]["description"].get<std::string>();
        const auto new_description = request["tools"][i]["function"]["description"].get<std::string>();
        const auto catalog = old_description.substr(old_description.find('<'));
        require(new_description.find(catalog.substr(0, catalog.rfind('>') + 1)) != std::string::npos,
                "client discovery catalog was modified");
    }

    Json replay = request;
    replay["messages"].push_back({{"role", "assistant"}, {"content", "Continuing"}});
    kvmem::adapt_agent_tools(replay, workbuddy);
    require(replay["tools"] == request["tools"], "later rounds must keep a stable adapted tool prefix");
    Json forced = input;
    kvmem::adapt_agent_tools(forced, "", AgentAdapterMode::WorkBuddy);
    require(forced == request, "explicit WorkBuddy mode must work without a User-Agent");

    Json malformed = Json::parse(R"({"tools":[null,{"type":"function","function":{"name":"ToolSearch",
        "description":"Preserve <available_deferred_tools> if the closing marker is absent."}}]})");
    const auto original = malformed;
    kvmem::adapt_agent_tools(malformed, workbuddy);
    require(malformed == original, "malformed declarations and partial catalogs must survive");

    for (const auto* description : {
             "New catalog format without the known markers",
             "</available_deferred_tools><available_deferred_tools>catalog</available_deferred_tools>",
             "<available_deferred_tools>catalog</available_deferred_tools></available_deferred_tools>"}) {
        malformed["tools"][1]["function"]["description"] = description;
        const auto unchanged = malformed;
        kvmem::adapt_agent_tools(malformed, workbuddy);
        require(malformed == unchanged, "unknown or ambiguous catalogs must survive");
    }
}

} // namespace

int main() try {
    check_detection();
    check_request();
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
