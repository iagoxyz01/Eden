// Run by test_integration.py against a live server: sdk_check SERVER FOLDER
// The character "ninja" is already compiled there, with fight_idle and light_punch.
#include <cstdio>

#include "spriteforge.hpp"

namespace sf = spriteforge;

#define CHECK(ok) \
  if (!(ok)) return std::fprintf(stderr, "line %d: %s\n", __LINE__, #ok), 1

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const std::filesystem::path folder = argv[2];
  try {
    const auto j = sf::Json::parse(R"({"a": [1, -2.5e-1, true, null], "b": "\u00e7\ud83d\ude00\n\"", "c": {}})");
    CHECK(j["a"].array()[1].number() == -0.25 && j["b"].string() == "\xC3\xA7\xF0\x9F\x98\x80\n\"");
    CHECK(sf::Json::parse(j.dump()).dump() == j.dump() && j["none"].is_null());
    for (const char* bad : {"", "{", "[1,]", "\"a", "{\"a\" 1}", "1 2", "nul", "\"\\u12\""}) {
      bool refused = false;
      try { sf::Json::parse(bad); } catch (const sf::Error&) { refused = true; }
      CHECK(refused);
    }
    CHECK(sf::detail::sha256("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sf::detail::sha256(std::string(119, 'a')) ==
          "31eba51c313a5c08226adf18d4a359cfdfd8d2e816b13f4af952f7ea6584dcfb");
    for (const char* bad : {"../x", "/x", "a/../../x", "C:/x", "a\\b", ""}) {
      bool refused = false;
      try { sf::detail::inside(folder, bad); } catch (const sf::Error&) { refused = true; }
      CHECK(refused);
    }

    sf::Client forge(argv[1]);
    CHECK(forge.versions("ninja")["current"].number() == 1);
    const auto first = forge.sync("ninja", folder);
    CHECK(first.version == 1 && !first.written.empty() && first.edited.empty());
    CHECK(forge.sync("ninja", folder).written.empty());
    const auto hash = forge.delivery_hash("ninja");

    int calls = 0;
    const auto job = forge.wait(forge.repair("ninja", "light_punch", {0}), [&](const sf::Json&) {
      ++calls;
      return true;
    }, std::chrono::milliseconds(20));
    CHECK(calls > 0 && job["result"]["redone"].array().size() == 1);
    CHECK(forge.delivery_hash("ninja") == hash);  // drawn again, and equal

    bool cancelled = false;
    try {
      forge.wait(forge.animate("ninja", {{"mode", "PRODUCTION"}, {"reuse", false}}),
                 [](const sf::Json&) { return false; }, std::chrono::milliseconds(20));
    } catch (const sf::Cancelled&) { cancelled = true; }
    CHECK(cancelled);

    int status = 0;
    try { forge.character("ninguém"); } catch (const sf::Error& error) { status = error.status; }
    CHECK(status == 404 || status == 422);
    status = -1;
    try { sf::Client("http://127.0.0.1:1").job("x"); } catch (const sf::Error& error) { status = error.status; }
    CHECK(status == 0);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
  std::puts("ok");
}
