//! \note Bra jobbat även här! Det enda jag kan klaga på är att vissa kommentarer är out of date
//!       eller överflödiga. En del tog jag bort, men en del beskriver det gamla systemet.
/**
 * @brief Demonstration of GPIO device drivers in C++:
 * 
 *        The following devices are used:
 *            - A button connected to pin 13 on the device toggles a timer.
 *            - The aforementioned timer toggles an LED every 100 ms when enabled.
 *            - Another timer reduces the effect of contact bounces after pushing the button.
 *            - A watchdog timer is used to restart the program if it gets stuck somewhere.
 *            - An EEPROM stream is used to store the LED state. On startup, this value is read;
 *              if the last stored state before power down was "on," the LED will automatically blink.
 */
#include "driver/atmega328p/adc.h"
#include "driver/atmega328p/eeprom.h"
#include "driver/atmega328p/gpio.h"
#include "driver/atmega328p/serial.h"
#include "driver/atmega328p/timer.h"
#include "driver/atmega328p/watchdog.h"

//! \note Sortera headerfilerna manuellt.
#include "target/system.h"
#include "ml/linreg/linreg.h"

using namespace driver::atmega328p;

namespace
{
/** Pointer to the system implementation. */
target::System* mySys{nullptr};
    
// Obtain a reference to the singleton serial device instance.
auto& serial{Serial::getInstance()};

/**
 * @brief Callback for the button.
 */
void buttonCallback() noexcept { mySys->handleButtonInterrupt(); }

/**
 * @brief Callback for the debounce timer.
 * 
 *        This callback is invoked whenever the debounce timer elapses.
 */
void debounceTimerCallback() noexcept { mySys->handleDebounceTimerInterrupt(); }

//! \note Denna kommentar är out of data.
/**
 * @brief Callback for the toggle timer.
 * 
 *        This callback is invoked whenever the toggle timer elapses.
 */
void predictTimerCallback() noexcept { mySys->handlepredictTimerInterrupt(); }

//! \note Denna funktion kan markeras noexcept.
constexpr int round(const double number)
{
    return 0.0 <= number ? static_cast<int>(number + 0.5) : static_cast<int>(number - 0.5);
}

/**
 * @brief Predict with the given linear regression model.
 * 
 * @param[in] linreg Linear regression model to predict with.
 * @param[in] inputData Input data to predict with.
 */
void printPredictions(const ml::linreg::Interface& linReg, 
                      const container::Vector<double>& inputData) noexcept
{
    // Terminate the function if no input data is provided.
    if (inputData.empty())
    {
        serial.printf("No input data!\n");
        return;
    }
    serial.printf("--------------------------------------------------------------------------------\n");

    // Perform prediction with each input value, print the result in the terminal.
    for (const auto& input : inputData)
    {
        const auto prediction{linReg.predict(input)};
        const auto mV{input * 1000.0};
        serial.printf("Input: %d mV, predicted output: %d Celsius\n", round(mV), round(prediction));
    }
    serial.printf("Epochs used: %d\n", linReg.getEpochsUsed());
    serial.printf("--------------------------------------------------------------------------------\n\n");
}
} // namespace

/**
 * @brief Initialize and run the system on the target MCU.
 * 
 * @return 0 on termination of the program (should never occur).
 */

int main()
{
    serial.setEnabled(true);
        
    // Learning rate for the training.
    constexpr double learningRate{0.225};
    constexpr uint8_t sensorPin{16U};

    // The data we want to train our model with.
    const container::Vector<double> trainInput{0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0};
    const container::Vector<double> trainOutput{-50.0, -40.0, -30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0, 40.0, 50.0};

    //! \note Menar du "Call the constructor" eller bara "Create a linear regression model"?
    // The constructor.
    ml::linreg::LinReg linReg{trainInput, trainOutput, serial};

    if (!linReg.trainWithNoEpoch(learningRate)) {
        serial.printf("Training failed!\n");
        return -1;
    }
    serial.printf("Training finished!\n");
    printPredictions(linReg, trainInput);

    // Initialize the GPIO devices.
    Gpio led{9U, Gpio::Direction::Output};
    Gpio button{8U, Gpio::Direction::InputPullup, buttonCallback};

    // Initialize the timers.
    Timer debounceTimer{300U, debounceTimerCallback};
    Timer predictTimer{60000UL, predictTimerCallback};

    // Obtain a reference to the singleton watchdog timer instance.
    auto& watchdog{Watchdog::getInstance()};

    // Obtain a reference to the singleton EEPROM instance.
    auto& eeprom{Eeprom::getInstance()};

    // Obtain a reference to the singleton ADC instance.
    auto& adc{Adc::getInstance()};

    // Initialize the system with the given hardware.
    target::System system{led, button, debounceTimer, predictTimer, serial, 
                          watchdog, eeprom, adc, linReg, sensorPin};
    mySys = &system;

    // Run the system perpetually on the target MCU.
    mySys->run();

    // This point should never be reached; the system is intended to run indefinitely on the target MCU.
    return 0;
}
