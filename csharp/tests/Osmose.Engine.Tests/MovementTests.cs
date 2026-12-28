using Osmose.Engine.Step;
using Xunit;

namespace Osmose.Engine.Tests;

public class MovementTests
{
    [Theory]
    [InlineData(1.0, 0.0, 0.999, true)] // presence map: any placeable value, whatever the draw
    [InlineData(0.3, 0.0, 0.999, true)]
    [InlineData(0.0, 0.0, 0.0, false)] // not placeable
    [InlineData(-99.0, 0.0, 0.0, false)] // the land marker of the shipped maps
    [InlineData(double.NaN, 0.0, 0.0, false)]
    [InlineData(double.NaN, 1.0, 0.0, false)]
    [InlineData(0.5, 1.0, 0.5, true)] // value == u * maxP: accepted (>=)
    [InlineData(0.5, 1.0, 0.5000000001, false)]
    [InlineData(0.25, 0.5, 0.0, true)] // proportional map, a zero draw always accepts
    [InlineData(-0.25, 0.5, 0.0, false)]
    public void Accepts_IsPythonsRule(double value, double maxP, double u, bool expected)
    {
        Assert.Equal(expected, Movement.Accepts(value, maxP, u));
    }

    [Fact]
    public void IsPlaceable_RejectsZeroNegativeAndNaN()
    {
        Assert.True(Movement.IsPlaceable(double.Epsilon));
        Assert.False(Movement.IsPlaceable(0.0));
        Assert.False(Movement.IsPlaceable(-0.0));
        Assert.False(Movement.IsPlaceable(double.NaN));
        Assert.True(Movement.IsPlaceable(double.PositiveInfinity));
    }

    [Fact]
    public void MapIndex_GuardsTheTableAndSameMapNeedsAgeAndStep()
    {
        // One species, a 3-age x 4-step table: index = age * 10 + step, so every cell is distinct
        // except where set equal to the previous diagonal.
        int[] table = new int[12];
        for (int a = 0; a < 3; a++)
        {
            for (int s = 0; s < 4; s++)
            {
                table[(a * 4) + s] = (a * 10) + s;
            }
        }

        table[(2 * 4) + 3] = table[(1 * 4) + 2]; // age 2, step 3 keeps age 1, step 2's map
        var m = new MovementParameters
        {
            MapSpeciesOffset = [0],
            MapIndex = table,
            MapIndexOffsets = [0, 12],
            MapIndexShape = [3, 4],
        };
        Assert.Equal(12, Movement.MapIndex(m, 0, 1, 2));
        Assert.Equal(-1, Movement.MapIndex(m, 0, 3, 0)); // age past the table
        Assert.Equal(-1, Movement.MapIndex(m, 0, 0, 4)); // step past the table
        Assert.Equal(-1, Movement.MapIndex(m, 0, -1, 0));
        Assert.Equal(-1, Movement.MapIndex(m, 1, 0, 0)); // a species without maps

        Assert.True(Movement.SameMap(m, 0, 2, 3, Movement.MapIndex(m, 0, 2, 3)));
        Assert.False(Movement.SameMap(m, 0, 1, 2, Movement.MapIndex(m, 0, 1, 2)));
        Assert.False(Movement.SameMap(m, 0, 0, 3, Movement.MapIndex(m, 0, 0, 3))); // age 0
        Assert.False(Movement.SameMap(m, 0, 2, 0, Movement.MapIndex(m, 0, 2, 0))); // step 0

        // Both outside the table: -1 == -1 is "same", as in Python (the school then goes out).
        Assert.True(Movement.SameMap(m, 0, 5, 3, Movement.MapIndex(m, 0, 5, 3)));
    }

    // A 3 x 4 map, row-major: placeable cells 3 (1.0), 7 (5.0) and 11 (0.2); -99, NaN and 0 are
    // not. tests/test_movement_placement_fallback.py holds the same table for the Python helper.
    private static readonly double[] FallbackMap = [0, 0, 0, 1.0, 0, -99.0, double.NaN, 5.0, 0, 0, 0, 0.2];

    [Theory]
    [InlineData(0.0, 3)] // presence: the floor(u * 3)-th placeable cell, whatever its value
    [InlineData(0.34, 7)]
    [InlineData(0.67, 11)]
    [InlineData(0.9999, 11)]
    public void FallbackCell_PresenceMapIsUniformOverPlaceableCells(double u, int expected)
    {
        Assert.Equal(expected, Movement.FallbackCell(FallbackMap, default, false, true, u));
    }

    [Theory]
    [InlineData(0.0, 3)] // weighted: the first cell whose running total passes u * 6.2
    [InlineData(0.1, 3)]
    [InlineData(0.2, 7)]
    [InlineData(0.97, 11)]
    public void FallbackCell_WeightedMapFollowsTheValues(double u, int expected)
    {
        Assert.Equal(expected, Movement.FallbackCell(FallbackMap, default, false, false, u));
    }

    [Theory]
    [InlineData(0.5, 3)] // gated: products 0.5 (cell 3), 0 (cell 7, not placeable), 0.2 (cell 11)
    [InlineData(0.8, 11)]
    public void FallbackCell_GatedMapFollowsMapTimesWeight(double u, int expected)
    {
        double[] weight = [1, 1, 1, 0.5, 1, 1, 1, 0.0, 1, 1, 1, 1.0];
        Assert.Equal(expected, Movement.FallbackCell(FallbackMap, weight, true, false, u));
    }

    [Fact]
    public void FallbackCell_IsMinusOneWithoutAPlaceableCell()
    {
        double[] none = [0, -99.0, double.NaN, 0];
        Assert.Equal(-1, Movement.FallbackCell(none, default, false, true, 0.5));
        Assert.Equal(-1, Movement.FallbackCell(none, default, false, false, 0.5));
    }
}
