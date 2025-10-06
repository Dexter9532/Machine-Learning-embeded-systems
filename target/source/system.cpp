//! \note Bra även här! Temperaturen predikteras dock inte i handlepredictTimerInterrupt.
//!       Se till att lägga till det (jag lade till ett förslag på hur det kan göras).
/**
 * @brief Generic system implementation details for an MCU with configurable hardware devices.
 */
#include <stdint.h>

#include "driver/adc/interface.h"
#include "driver/eeprom/interface.h"
#include "driver/gpio/interface.h"
#include "driver/serial/interface.h"
#include "driver/timer/interface.h"
#include "driver/watchdog/interface.h"

//! \note target/system bör inkluderas efter ml/linreg/interface.h.
#include "target/system.h"
#include "ml/linreg/interface.h"

namespace target
{
namespace
{
constexpr int round(const double number) noexcept
{
    return 0.0 <= number ? static_cast<int>(number + 0.5) : static_cast<int>(number - 0.5);
}
} // namespace

/**
 * @brief Structure of LED state parameters.
 */
namespace LedState
{
    /** LED state address in EEPROM. */
    static constexpr uint8_t address{0U};

    /** Enabled state value in EEPROM. */
    static constexpr uint8_t enabled{1U};
};

// -----------------------------------------------------------------------------
System::System(driver::GpioInterface& led, driver::GpioInterface& button,
               driver::TimerInterface& debounceTimer, driver::TimerInterface& predictTimer,
               driver::SerialInterface& serial, driver::WatchdogInterface& watchdog,
               driver::EepromInterface& eeprom, driver::AdcInterface& adc,
               ml::linreg::Interface& linReg, const uint8_t sensorPin) noexcept
    : myLed{led}
    , myButton{button}
    , myDebounceTimer{debounceTimer}
    , myPredictTimer{predictTimer}
    , mySerial{serial}
    , myWatchdog{watchdog}
    , myEeprom{eeprom}
    , myAdc{adc}
    , myLinReg{linReg}
    , mySensorPin{sensorPin}
{
    myButton.enableInterrupt(true);
    mySerial.setEnabled(true);
    myWatchdog.setEnabled(true);
    myPredictTimer.start();
    myAdc.setEnabled(true);
}

// -----------------------------------------------------------------------------
System::~System() noexcept
{
    myLed.write(false);
    myButton.enableInterrupt(false);
    myDebounceTimer.stop();
    myPredictTimer.stop();
    myWatchdog.setEnabled(false);
}

// -----------------------------------------------------------------------------
void System::enableSerialTransmission(const bool enable) noexcept
{
    mySerial.setEnabled(enable);
}

// -----------------------------------------------------------------------------
void System::handleButtonInterrupt() noexcept
{
    myButton.enableInterruptOnPort(false);
    myDebounceTimer.start();
    if (myButton.read()) { handleButtonPressed(); }
}

// -----------------------------------------------------------------------------
void System::handleDebounceTimerInterrupt() noexcept
{
    myDebounceTimer.stop();
    myButton.enableInterruptOnPort(true);
}

// -----------------------------------------------------------------------------
void System::handlepredictTimerInterrupt() noexcept 
{
    //! \remark Temperaturen predikteras inte när timern löpte ut!
    //!         Lägg förslagsvis till följande i systemet:
#ifdef SUGGESTION
    const auto inputVoltage{myAdc.inputVoltage(mySensorPin)};
    const auto prediction{myLinReg.predict(inputVoltage)};
    mySerial.printf("The temperature is: %d \n", round(prediction));
#endif
}

// -----------------------------------------------------------------------------
void System::run() noexcept
{
    mySerial.printf("Running the system!\n");
    
    while (1)
    {
        myWatchdog.reset();
    }
}

// -----------------------------------------------------------------------------
void System::handleButtonPressed() noexcept
{
    mySerial.printf("Button pressed!\n");
    const auto inputVoltage{myAdc.inputVoltage(mySensorPin)};
    const auto prediction{myLinReg.predict(inputVoltage)};
    
    mySerial.printf("The temperature is: %d \n", round(prediction));
    myPredictTimer.restart();
}
} // namespace target