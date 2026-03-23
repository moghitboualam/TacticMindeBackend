package com.tactimind.model;

import jakarta.persistence.*;
import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Data;
import lombok.NoArgsConstructor;

@Data
@Builder
@NoArgsConstructor
@AllArgsConstructor
@Entity
@Table(name = "formations")
public class Formation {

    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;

    @Column(nullable = false, unique = true)
    private String name; // e.g., "4-3-3", "4-4-2"

    @Column(columnDefinition = "TEXT", nullable = false)
    private String positionsJson; // Store the predefined x,y coordinates for 11 positions as JSON
}
