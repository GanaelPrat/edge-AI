#include "Arduino_RouterBridge.h"
#include "ArduinoGraphics.h"
#include "Arduino_LED_Matrix.h"

ArduinoLEDMatrix matrix;

void showMatrixText(const String &label) {
  matrix.clear();
  matrix.beginDraw();
  matrix.stroke(255, 255, 255);
  matrix.textFont(Font_4x6);
  matrix.beginText(0, 1, 255, 255, 255);
  matrix.print(label);
  matrix.endText();
  matrix.endDraw();
}

void onSetStatus(String status) {
  showMatrixText(status);
}

void setup() {
  Bridge.begin();
  matrix.begin();
  matrix.setGrayscaleBits(8);
  showMatrixText("RDY");

  // Expose safe callback for Python Bridge.notify("set_status", ...)
  Bridge.provide_safe("set_status", onSetStatus);
}

void loop() {
  // Bridge handles incoming RPC calls automatically
}