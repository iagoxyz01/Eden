// Asks a running SpriteForge for a character and puts the files in a game folder.
//
//   g++ -std=c++17 -I../../src/spriteforge/sdk import_character.cpp -o import_character
//   ./import_character "lutadora de fogo com espada" lutadora ../meu-jogo adam
//
// On Windows with MinGW, add -lws2_32. A fifth argument picks animations: fight_idle,light_punch
#include <cstdio>
#include <sstream>

#include "spriteforge.hpp"

int main(int argc, char** argv) {
  if (argc < 5) {
    std::fprintf(stderr, "use: import_character TEXT ID GAME_FOLDER FORMAT [ANIMATIONS] [SERVER]\n");
    return 2;
  }
  try {
    spriteforge::Client forge(argc > 6 ? argv[6] : "http://127.0.0.1:8000");
    spriteforge::Json::Object options;
    if (argc > 5 && argv[5][0]) {  // chosen by name, drawn by code
      spriteforge::Json::Array names;
      std::stringstream list(argv[5]);
      for (std::string name; std::getline(list, name, ',');) names.push_back(name);
      options = {{"animations", names}, {"mode", "PRODUCTION"}};
    }
    const auto done = forge.make(argv[1], argv[2], argv[3], argv[4], [](const spriteforge::Json& job) {
      std::printf("%3.0f%%  %s\n", job["progress"].number() * 100, job["message"].string().c_str());
      return true;  // false would cancel it
    }, options);
    std::printf("version %d, %zu files\n", done.version, done.written.size());
  } catch (const spriteforge::Error& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
