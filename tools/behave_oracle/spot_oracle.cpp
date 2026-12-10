// Generates crates/simfire-core/tests/data/spot_reference.csv using the USFS behave library:
// maximum flat-terrain spotting distance from a surface fire and firebrand ignition
// probability. Build like oracle.cpp (see README.md).
#include <cstdio>
#include "spot.h"
#include "ignite.h"

int main() {
    printf("kind,a,b,c,value\n");
    // a = flame length m, b = 20-ft wind m/s, c = downwind cover height m -> distance m
    const double flames[] = {0.3, 1.0, 2.0, 4.0, 8.0, 15.0};
    const double winds[] = {0.0, 2.0, 5.0, 10.0, 15.0, 25.0};
    const double covers[] = {0.0, 1.0, 5.0, 15.0, 30.0};
    for (double fl : flames) for (double w : winds) for (double c : covers) {
        Spot spot;
        spot.setDownwindCanopyMode(SpotDownWindCanopyMode::CLOSED);
        spot.setDownwindCoverHeight(c, LengthUnits::Meters);
        spot.setFlameLength(fl, LengthUnits::Meters);
        spot.setWindSpeedAtTwentyFeet(w, SpeedUnits::MetersPerSecond);
        spot.setLocation(SpotFireLocation::RIDGE_TOP);
        spot.setRidgeToValleyDistance(0, LengthUnits::Meters);
        spot.setRidgeToValleyElevation(0, LengthUnits::Meters);
        spot.calculateSpottingDistanceFromSurfaceFire();
        printf("spot,%g,%g,%g,%.6f\n", fl, w, c,
               spot.getMaxFlatTerrainSpottingDistanceFromSurfaceFire(LengthUnits::Meters));
    }
    // a = canopy height m, b = 20-ft wind m/s, c = crown fireline intensity kW/m -> distance m
    const double heights[] = {5.0, 15.0, 30.0};
    const double cwinds[] = {0.0, 3.0, 8.0, 15.0, 25.0};
    const double ints[] = {500.0, 2000.0, 10000.0, 40000.0, 100000.0};
    for (double ht : heights) for (double w : cwinds) for (double fi : ints) {
        Spot spot;
        spot.setDownwindCanopyMode(SpotDownWindCanopyMode::CLOSED);
        spot.setTreeHeight(ht, LengthUnits::Meters);
        spot.setFirelineIntensity(fi, FirelineIntensityUnits::KilowattsPerMeter);
        spot.setWindSpeedAtTwentyFeet(w, SpeedUnits::MetersPerSecond);
        spot.setLocation(SpotFireLocation::RIDGE_TOP);
        spot.setRidgeToValleyDistance(0, LengthUnits::Meters);
        spot.setRidgeToValleyElevation(0, LengthUnits::Meters);
        spot.calculateSpottingDistanceFromActiveCrown();
        printf("crown,%g,%g,%g,%.6f\n", ht, w, fi,
               spot.getMaxMountainousTerrainSpottingDistanceFromActiveCrown(LengthUnits::Meters));
    }
    // a = air temperature C, b = sun shade fraction, c = 1-h moisture fraction -> probability
    const double temps[] = {0.0, 15.0, 25.0, 35.0, 45.0};
    const double shades[] = {0.0, 0.5, 1.0};
    const double moists[] = {0.02, 0.03, 0.05, 0.08, 0.12, 0.20, 0.35};
    for (double t : temps) for (double s : shades) for (double m : moists) {
        Ignite ig;
        ig.setAirTemperature(t, TemperatureUnits::Celsius);
        ig.setSunShade(s, FractionUnits::Fraction);
        ig.setMoistureOneHour(m, FractionUnits::Fraction);
        ig.setMoistureHundredHour(m, FractionUnits::Fraction);
        printf("ignite,%g,%g,%g,%.8f\n", t, s, m,
               ig.calculateFirebrandIgnitionProbability(FractionUnits::Fraction));
    }
}
