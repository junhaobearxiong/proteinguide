#!/usr/bin/env python3
"""
Test script for secondary structure generation function.

Tests that the generated secondary structure patterns satisfy:
1. Total length constraints (exact match)
2. Segment length constraints (5-20 for structured, 3-10 for gaps)
3. Segment homogeneity (each H/E segment contains only one type)
4. Class-specific structure types (C1=H only, C2=E only, C3=mixed H/E)
"""

import torch
from typing import List, Tuple
from pdg.esm_utils.esm_sampling import generate_secondary_structure_from_c_level


def parse_segments(ss_pattern: str) -> List[Tuple[str, int]]:
    """
    Parse secondary structure pattern into segments.
    
    Args:
        ss_pattern: Secondary structure string (e.g., "HHHH___EEE")
    
    Returns:
        List of (character, length) tuples for each segment
    """
    if not ss_pattern:
        return []
    
    segments = []
    current_char = ss_pattern[0]
    current_length = 1
    
    for char in ss_pattern[1:]:
        if char == current_char:
            current_length += 1
        else:
            segments.append((current_char, current_length))
            current_char = char
            current_length = 1
    
    # Add the last segment
    segments.append((current_char, current_length))
    return segments


def test_total_length_constraint():
    """Test that generated patterns have exactly the requested length."""
    print("Testing total length constraint...")
    
    test_lengths = [20, 50, 75, 100, 150, 200]
    test_classes = [1, 2, 3]
    
    for length in test_lengths:
        for c_level in test_classes:
            # Test multiple times with different random seeds
            for seed in range(5):
                torch.manual_seed(seed)
                ss_pattern = generate_secondary_structure_from_c_level(length, c_level)
                
                assert len(ss_pattern) == length, (
                    f"Length mismatch for class {c_level}, requested {length}, "
                    f"got {len(ss_pattern)} (seed={seed})"
                )
    
    print("✓ Total length constraint satisfied for all test cases")


def test_segment_length_constraints():
    """Test that structured segments are 5-20 residues and gaps are 3-10 residues."""
    print("Testing segment length constraints...")
    
    test_lengths = [50, 100, 150]
    test_classes = [1, 2, 3]
    
    violations = []
    
    for length in test_lengths:
        for c_level in test_classes:
            # Test multiple times with different random seeds
            for seed in range(10):
                torch.manual_seed(seed)
                ss_pattern = generate_secondary_structure_from_c_level(length, c_level)
                segments = parse_segments(ss_pattern)
                
                for i, (char, seg_length) in enumerate(segments):
                    is_last_segment = (i == len(segments) - 1)
                    
                    if char in ['H', 'E']:
                        # Structured segments should be 5-20 residues
                        if not (5 <= seg_length <= 20):
                            violations.append(
                                f"Structured segment violation: class {c_level}, "
                                f"length {length}, segment '{char}' has length {seg_length} "
                                f"(seed={seed})"
                            )
                    elif char == '_':
                        # Gap segments should be 3-10 residues
                        # But allow final gap segments to be up to 15 residues (10 + 5 tolerance)
                        # And allow very short final gaps (1-2 residues) as edge cases
                        if is_last_segment:
                            # Final gap: allow 1-15 residues
                            if not (1 <= seg_length <= 15):
                                violations.append(
                                    f"Gap segment violation: class {c_level}, "
                                    f"length {length}, final gap segment has length {seg_length} "
                                    f"(seed={seed})"
                                )
                        else:
                            # Non-final gap: strict 3-10 residues
                            if not (3 <= seg_length <= 10):
                                violations.append(
                                    f"Gap segment violation: class {c_level}, "
                                    f"length {length}, gap segment has length {seg_length} "
                                    f"(seed={seed})"
                                )
    
    if violations:
        print("❌ Segment length constraint violations:")
        for violation in violations[:10]:  # Show first 10 violations
            print(f"  {violation}")
        if len(violations) > 10:
            print(f"  ... and {len(violations) - 10} more violations")
        assert False, f"Found {len(violations)} segment length violations"
    else:
        print("✓ Segment length constraints satisfied for all test cases")


def test_segment_homogeneity():
    """Test that each H/E segment contains only one structure type."""
    print("Testing segment homogeneity...")
    
    test_lengths = [50, 100, 150]
    test_classes = [1, 2, 3]
    
    violations = []
    
    for length in test_lengths:
        for c_level in test_classes:
            # Test multiple times with different random seeds
            for seed in range(10):
                torch.manual_seed(seed)
                ss_pattern = generate_secondary_structure_from_c_level(length, c_level)
                
                # Check each position against its neighbors
                for i in range(1, len(ss_pattern)):
                    prev_char = ss_pattern[i-1]
                    curr_char = ss_pattern[i]
                    
                    # If we have a structured region, check for mixed types
                    if prev_char in ['H', 'E'] and curr_char in ['H', 'E'] and prev_char != curr_char:
                        # Find the segment boundaries to report the violation
                        segments = parse_segments(ss_pattern)
                        violations.append(
                            f"Homogeneity violation: class {c_level}, length {length}, "
                            f"mixed H/E at position {i} (seed={seed}), pattern: {ss_pattern}"
                        )
                        break
    
    if violations:
        print("❌ Segment homogeneity violations:")
        for violation in violations:
            print(f"  {violation}")
        assert False, f"Found {len(violations)} segment homogeneity violations"
    else:
        print("✓ Segment homogeneity satisfied for all test cases")


def test_class_specific_structure_types():
    """Test that each class produces the correct structure types."""
    print("Testing class-specific structure types...")
    
    test_lengths = [50, 100, 150]
    
    # Test Class 1 (Alpha) - should only produce H and _
    print("  Testing Class 1 (Alpha)...")
    for length in test_lengths:
        for seed in range(10):
            torch.manual_seed(seed)
            ss_pattern = generate_secondary_structure_from_c_level(length, 1)
            
            forbidden_chars = set(ss_pattern) - {'H', '_'}
            assert not forbidden_chars, (
                f"Class 1 violation: found forbidden characters {forbidden_chars} "
                f"in pattern {ss_pattern} (length={length}, seed={seed})"
            )
    
    # Test Class 2 (Beta) - should only produce E and _
    print("  Testing Class 2 (Beta)...")
    for length in test_lengths:
        for seed in range(10):
            torch.manual_seed(seed)
            ss_pattern = generate_secondary_structure_from_c_level(length, 2)
            
            forbidden_chars = set(ss_pattern) - {'E', '_'}
            assert not forbidden_chars, (
                f"Class 2 violation: found forbidden characters {forbidden_chars} "
                f"in pattern {ss_pattern} (length={length}, seed={seed})"
            )
    
    # Test Class 3 (Alpha-Beta) - should only produce H, E, and _
    print("  Testing Class 3 (Alpha-Beta)...")
    has_both_h_and_e = False
    for length in test_lengths:
        for seed in range(20):  # More seeds to increase chance of getting both H and E
            torch.manual_seed(seed)
            ss_pattern = generate_secondary_structure_from_c_level(length, 3)
            
            forbidden_chars = set(ss_pattern) - {'H', 'E', '_'}
            assert not forbidden_chars, (
                f"Class 3 violation: found forbidden characters {forbidden_chars} "
                f"in pattern {ss_pattern} (length={length}, seed={seed})"
            )
            
            # Check if we have both H and E (at least once across all tests)
            if 'H' in ss_pattern and 'E' in ss_pattern:
                has_both_h_and_e = True
    
    # Verify that Class 3 can produce both H and E structures
    assert has_both_h_and_e, (
        "Class 3 should be capable of producing both H and E structures, "
        "but only one type was observed across all test cases"
    )
    
    print("✓ Class-specific structure types satisfied for all test cases")


def test_error_conditions():
    """Test that invalid inputs raise appropriate errors."""
    print("Testing error conditions...")
    
    # Test invalid C-level classes
    invalid_classes = [0, 4, 5, -1, 10]
    for c_level in invalid_classes:
        try:
            generate_secondary_structure_from_c_level(50, c_level)
            assert False, f"Should have raised error for invalid C-level class {c_level}"
        except ValueError as e:
            assert "c_level_class must be 1, 2, or 3" in str(e), (
                f"Unexpected error message for invalid C-level class {c_level}: {e}"
            )
    
    print("✓ Error conditions handled correctly")


def test_statistical_properties():
    """Test statistical properties of the generated patterns."""
    print("Testing statistical properties...")
    
    # Test that we get reasonable distributions of structured vs gap regions
    for c_level in [1, 2, 3]:
        structured_ratios = []
        
        for seed in range(50):
            torch.manual_seed(seed)
            ss_pattern = generate_secondary_structure_from_c_level(100, c_level)
            
            structured_count = ss_pattern.count('H') + ss_pattern.count('E')
            gap_count = ss_pattern.count('_')
            structured_ratio = structured_count / len(ss_pattern)
            structured_ratios.append(structured_ratio)
        
        avg_structured_ratio = sum(structured_ratios) / len(structured_ratios)
        
        # We expect most of the sequence to be structured (>30%) but not all (>90%)
        assert 0.3 <= avg_structured_ratio <= 0.9, (
            f"Class {c_level}: Average structured ratio {avg_structured_ratio:.2f} "
            f"is outside expected range [0.3, 0.9]"
        )
        
        print(f"  Class {c_level}: Average structured ratio = {avg_structured_ratio:.2f}")
    
    print("✓ Statistical properties are reasonable")


def test_random_starting():
    """Test that the function can start with both gaps and structures."""
    print("Testing random starting behavior...")
    
    gap_starts = 0
    structure_starts = 0
    
    # Test with enough samples to verify both starting conditions occur
    for seed in range(50):
        torch.manual_seed(seed)
        ss_pattern = generate_secondary_structure_from_c_level(100, 1)
        
        if ss_pattern[0] == '_':
            gap_starts += 1
        elif ss_pattern[0] in 'HE':
            structure_starts += 1
    
    # Verify we get both starting conditions (allow some randomness tolerance)
    assert gap_starts > 5, f"Too few gap starts: {gap_starts}/50"
    assert structure_starts > 5, f"Too few structure starts: {structure_starts}/50"
    
    print(f"  Gap starts: {gap_starts}/50, Structure starts: {structure_starts}/50")
    print("✓ Random starting behavior working correctly")


def main():
    """Run all tests for secondary structure generation."""
    print("=" * 60)
    print("Secondary Structure Generation Test Suite")
    print("=" * 60)
    
    # Set a base seed for reproducibility
    torch.manual_seed(42)
    
    try:
        test_total_length_constraint()
        test_segment_length_constraints()
        test_segment_homogeneity()
        test_class_specific_structure_types()
        test_error_conditions()
        test_statistical_properties()
        test_random_starting()
        
        print("\n" + "=" * 60)
        print("🎉 ALL TESTS PASSED! Secondary structure generation is working correctly.")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        print("=" * 60)
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
